# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Stage 2 Hopper SM90a GDN pure-WGMMA WY recurrent state-propagation kernel.

Consumes raw ``Q`` and ``K`` plus Stage 1 WY workspaces (``ws_w``, ``ws_u0``,
``ws_aqk``, ``ws_g_factors``) via TMA with decoupled Load (Warp 0) and Store
(Warp 1) warps.

Each chunk executes only TWO serial WGMMA stages on the state critical path:
  1. ``SW = S @ W^T`` and ``O1 = S @ Q^T`` (overlapped with ``S *= exp(G_{L-1})``)
  2. ``U = U_0 - SW`` -> overlapped ``O += U @ A_qk^T`` and ``S += U_dec @ K``
     (zero-copy MN-major dual view of ``K``).

When ``transition_only=True`` (used by intracard CP Pass 1B for ``M_seg``),
skips ``Q``, ``U_0``, ``A_qk``, and output stores completely.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, warp, warpgroup

from . import CHUNK_SIZE, HEAD_SIZE, VALUE_SIZE
from ._common import (
    _STATE_VALUE_TILE,
    _WARP_GROUP_SIZE,
    _WGMMA_K,
    _acquire,
    _cas_next,
    _convert_c_layout_to_a_layout,
    _fence_acq_rel_gpu,
    _fence_async_global,
    _fence_register_fragment,
    _inc,
    _inc_done,
    _load_global_cg_f32x4,
    _load_global_cs_f32x2,
    _make_acc_into_op,
    _peek,
    _precomputed_lpt32_sequence,
    _ptr_to_i64,
    _release,
    _sleep64,
    _store_global_cg_f32x4,
    _store_global_cs_f32x2,
    _wgmma_gemm,
)

_SMEM_ALLOCATOR = getattr(cutlass, "memory", cutlass.utils).SmemAllocator

_K2_IN_STAGES_V64 = 3
_K2_IN_STAGES_V128 = 2
_K2_STATE_IN_STAGES_V64 = 4
_K2_STATE_IN_STAGES_V128 = 3
_K2_STATE_IN_STAGES_NOOUT_V128 = 4
_K2_STATE_IN_STAGES_NOOUT_V64 = 5
_K2_OUT_STAGES = 2
_K2_JOB_STAGES = 4
_K2_JOB_FIELDS = 8
_K2_PRODUCER_REGS_V64 = 40
_K2_STATE_REGS_V64 = 248
_K2_PRODUCER_REGS_V128 = 40
_K2_STATE_REGS_V128 = 232
_SCAN_M_STRIDE = HEAD_SIZE + 8


@cute.jit
def _store_output_tail(
    s_out: cute.Tensor,
    output: cute.Tensor,
    stage: cutlass.Int32,
    start: cutlass.Int32,
    valid: cutlass.Int32,
    head: cutlass.Int32,
    v_start: cutlass.Int32,
    lane: cutlass.Int32,
    width: cutlass.Constexpr[int],
):
    # K_SW128 (Swizzle(3, 3, 3) on BF16) XORs the 8-element vector index inside
    # each 64-col tile with (row & 7) while keeping every 16-byte vector
    # contiguous and aligned. Apply the XOR before dropping the swizzled layout.
    vectors_per_row = width // 8
    atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128)
    vec = cute.make_rmem_tensor((8,), cutlass.BFloat16)
    for index in cutlass.range(lane, valid * cutlass.Int32(vectors_per_row), 32, unroll=1):
        row = index // vectors_per_row
        vec_col = index % vectors_per_row
        col = vec_col * 8
        swiz_col = (vec_col ^ (row & cutlass.Int32(7))) * 8
        src = cute.domain_offset((row, swiz_col, stage), s_out)
        dst = cute.domain_offset((start + row, head, v_start + col), output)
        cute.copy(atom, cute.make_tensor(src.iterator.align(16), cute.make_layout(8)), vec)
        cute.copy(atom, vec, cute.make_tensor(dst.iterator.align(16), cute.make_layout(8)))


@cute.jit
def _load_gf_pair(
    s_gf: cute.Tensor,
    row_idx: cutlass.Constexpr[int],
    ti0: cutlass.Int32,
    st: cutlass.Int32,
):
    # s_gf has layout (2, CHUNK_SIZE, stages):(CHUNK_SIZE, 1, 2 * CHUNK_SIZE) with a
    # 128-byte aligned SMEM base; token_coords pairs are always even-aligned
    # (ti0 = 8*k + 2*(lane % 4), ti1 = ti0 + 1), so every 2-float slice is 8-byte aligned.
    atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Float32, num_bits_per_copy=64)
    vec = cute.make_rmem_tensor((2,), cutlass.Float32)
    row = s_gf[row_idx, None, st]
    cute.copy(atom, cute.make_tensor((row.iterator + ti0).align(8), cute.make_layout(2)), vec)
    return vec[0], vec[1]


@cute.jit
def _load_state_cs_f32x2(
    state_acc: cute.Tensor,
    state_coords: cute.Tensor,
    state_tensor: cute.Tensor,
    slot: cutlass.Int32,
    v_head: cutlass.Int32,
    state_v_start: cutlass.Int32,
) -> None:
    # m64n128k16 C-fragment pairs (base, base+1) and (base+2, base+3) are always
    # contiguous along K with even ki, and all state tensors are K-contiguous & 16B-aligned.
    for base in cutlass.range_constexpr(0, cute.size(state_acc), 4):
        vi0, ki0 = state_coords[base]
        vi2, ki2 = state_coords[base + 2]
        row0 = state_tensor[slot, v_head, state_v_start + vi0, None]
        row2 = state_tensor[slot, v_head, state_v_start + vi2, None]
        v0, v1 = _load_global_cs_f32x2(_ptr_to_i64((row0.iterator + ki0).align(8)))
        v2, v3 = _load_global_cs_f32x2(_ptr_to_i64((row2.iterator + ki2).align(8)))
        state_acc[base] = v0
        state_acc[base + 1] = v1
        state_acc[base + 2] = v2
        state_acc[base + 3] = v3


@cute.jit
def _store_state_cs_f32x2(
    state_acc: cute.Tensor,
    state_coords: cute.Tensor,
    state_tensor: cute.Tensor,
    slot: cutlass.Int32,
    v_head: cutlass.Int32,
    state_v_start: cutlass.Int32,
) -> None:
    for base in cutlass.range_constexpr(0, cute.size(state_acc), 4):
        vi0, ki0 = state_coords[base]
        vi2, ki2 = state_coords[base + 2]
        row0 = state_tensor[slot, v_head, state_v_start + vi0, None]
        row2 = state_tensor[slot, v_head, state_v_start + vi2, None]
        _store_global_cs_f32x2(
            _ptr_to_i64((row0.iterator + ki0).align(8)),
            state_acc[base],
            state_acc[base + 1],
        )
        _store_global_cs_f32x2(
            _ptr_to_i64((row2.iterator + ki2).align(8)),
            state_acc[base + 2],
            state_acc[base + 3],
        )


class GDNK2Kernel:
    """Pure-WGMMA Hopper SM90a WY recurrence kernel consuming K1 workspaces."""

    def __init__(
        self,
        *,
        has_initial_state: bool = False,
        store_final_state: bool = False,
        value_tile: int = VALUE_SIZE,
        single_state_owner: bool = False,
        single_sequence: bool = False,
        length_ranked_sequence_order: bool = True,
        use_initial_state_indices: bool = False,
        use_final_state_indices: bool = False,
        strided_inputs: bool = False,
        transition_only: bool = False,
        segment_mode: bool = False,
        num_segments: int = 1,
        segment_sm_count: int = 0,
        packed_persist: bool = False,
        fold_scale: bool = False,
        inline_cp_scan: bool = False,
    ) -> None:
        if value_tile not in (64, VALUE_SIZE):
            raise ValueError(f"unsupported value_tile: {value_tile}")
        self.has_initial_state = has_initial_state
        self.store_final_state = store_final_state
        self.value_tile = value_tile
        self.single_state_owner = single_state_owner
        self.single_sequence = single_sequence
        self.state_value_tile = _STATE_VALUE_TILE
        self.length_ranked_sequence_order = length_ranked_sequence_order and not single_sequence
        self.use_initial_state_indices = use_initial_state_indices
        self.use_final_state_indices = use_final_state_indices
        self.strided_inputs = strided_inputs
        self.transition_only = transition_only
        if segment_mode and (
            (value_tile == 64) != single_state_owner or transition_only or num_segments < 2 or segment_sm_count < 1
        ):
            raise ValueError("staggered propagation requires matching tile/owner, multiple segments and a positive SM count")
        self.segment_mode = segment_mode
        self.num_segments = num_segments
        self.segment_sm_count = segment_sm_count
        self.threads_per_cta = (2 if single_state_owner else 3) * _WARP_GROUP_SIZE
        if transition_only:
            self.in_stages = _K2_STATE_IN_STAGES_NOOUT_V64
        else:
            self.in_stages = _K2_IN_STAGES_V64 if single_state_owner else _K2_IN_STAGES_V128
        self.out_stages = _K2_OUT_STAGES
        self.packed_persist = packed_persist
        self.fold_scale = fold_scale
        self.inline_cp_scan = inline_cp_scan
        self.use_job_pipe = self.packed_persist or self.segment_mode
        self.early_u0 = not self.transition_only
        self.early_val_new = not self.transition_only
        if inline_cp_scan and (
            not single_state_owner
            or value_tile != 64
            or transition_only
            or segment_mode
            or packed_persist
            or single_sequence
            or self.in_stages < 3
        ):
            raise ValueError(
                "inline_cp_scan requires V64 single_state_owner non-persistent non-transition K2 with >=3 in_stages"
            )
        if packed_persist and (
            single_sequence
            or single_state_owner
            or transition_only
            or segment_mode
            or value_tile != VALUE_SIZE
            or self.in_stages != 2
            or self.out_stages != 2
        ):
            raise ValueError("packed scheduling requires independent V128 chains with two-stage rings")

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        ws_aqk: cute.Tensor,
        ws_w: cute.Tensor,
        ws_u0: cute.Tensor,
        ws_g_factors: cute.Tensor,
        cu_seqlens: cute.Tensor,
        seq_chunk_offsets: cute.Tensor,
        initial_state_indices: cute.Tensor,
        final_state_indices: cute.Tensor,
        initial_state: cute.Tensor,
        output: cute.Tensor,
        final_state: cute.Tensor,
        num_sequences: cutlass.Int32,
        num_q_heads: cutlass.Int32,
        num_v_heads: cutlass.Int32,
        total_tokens: cutlass.Int32,
        total_chunks: cutlass.Int32,
        scale: cutlass.Float32,
        stream: cuda.CUstream,
    ) -> None:
        # Keep the ordinary and CP entry ABI unchanged. Output is an unused
        # placeholder for the compile-time-disabled continuation tensor.
        grid_x = num_sequences * num_v_heads * cutlass.Int32(VALUE_SIZE // self.value_tile)
        self.launch_segment(
            q,
            k,
            ws_aqk,
            ws_w,
            ws_u0,
            ws_g_factors,
            cu_seqlens,
            seq_chunk_offsets,
            initial_state_indices,
            final_state_indices,
            initial_state,
            output,
            final_state,
            num_sequences,
            num_q_heads,
            num_v_heads,
            total_tokens,
            total_chunks,
            scale,
            output,
            cu_seqlens,
            grid_x,
            stream,
        )

    @cute.jit
    def launch_segment(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        ws_aqk: cute.Tensor,
        ws_w: cute.Tensor,
        ws_u0: cute.Tensor,
        ws_g_factors: cute.Tensor,
        cu_seqlens: cute.Tensor,
        seq_chunk_offsets: cute.Tensor,
        initial_state_indices: cute.Tensor,
        final_state_indices: cute.Tensor,
        initial_state: cute.Tensor,
        output: cute.Tensor,
        final_state: cute.Tensor,
        num_sequences: cutlass.Int32,
        num_q_heads: cutlass.Int32,
        num_v_heads: cutlass.Int32,
        total_tokens: cutlass.Int32,
        total_chunks: cutlass.Int32,
        scale: cutlass.Float32,
        cont_state: cute.Tensor,
        control: cute.Tensor,
        grid_x: cutlass.Int32,
        stream: cuda.CUstream,
    ) -> None:
        state_op = warpgroup.MmaF16BF16Op(
            cutlass.BFloat16,
            cutlass.Float32,
            (self.state_value_tile, HEAD_SIZE, _WGMMA_K),
            warpgroup.OperandSource.RMEM,
            OperandMajorMode.K,
            OperandMajorMode.MN,
        )
        tok64_op = warpgroup.MmaF16BF16Op(
            cutlass.BFloat16,
            cutlass.Float32,
            (self.state_value_tile, CHUNK_SIZE, _WGMMA_K),
            warpgroup.OperandSource.RMEM,
            OperandMajorMode.K,
            OperandMajorMode.K,
        )
        state_mma = cute.make_tiled_mma(cute.make_mma_atom(state_op), cute.make_layout((1, 1, 1)))
        tok64_mma = cute.make_tiled_mma(cute.make_mma_atom(tok64_op), cute.make_layout((1, 1, 1)))

        op_atom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, cutlass.BFloat16)
        qk_layout = cute.tile_to_shape(op_atom, (CHUNK_SIZE, HEAD_SIZE, self.in_stages), (0, 1, 2))
        tok_op_layout = cute.tile_to_shape(op_atom, (CHUNK_SIZE, CHUNK_SIZE, self.in_stages), (0, 1, 2))

        u0_layout = cute.tile_to_shape(op_atom, (CHUNK_SIZE, self.value_tile, self.in_stages), (0, 1, 2))
        out_layout = cute.tile_to_shape(op_atom, (CHUNK_SIZE, self.value_tile, self.out_stages), (0, 1, 2))
        gf_smem_layout = cute.make_layout(
            (2, CHUNK_SIZE, self.in_stages),
            stride=(CHUNK_SIZE, 1, 2 * CHUNK_SIZE),
        )

        vh_chunks = total_chunks * num_v_heads
        ws_tok_g_layout = cute.make_layout(
            (CHUNK_SIZE, CHUNK_SIZE, vh_chunks),
            stride=(CHUNK_SIZE, 1, CHUNK_SIZE * CHUNK_SIZE),
        )
        ws_key_g_layout = cute.make_layout(
            (CHUNK_SIZE, HEAD_SIZE, vh_chunks),
            stride=(HEAD_SIZE, 1, CHUNK_SIZE * HEAD_SIZE),
        )
        ws_gf_g_layout = cute.make_layout(
            (2, CHUNK_SIZE, vh_chunks),
            stride=(CHUNK_SIZE, 1, 2 * CHUNK_SIZE),
        )
        aqk_g = cute.make_tensor(ws_aqk.iterator, ws_tok_g_layout)
        w_g = cute.make_tensor(ws_w.iterator, ws_key_g_layout)
        u0_g = cute.make_tensor(ws_u0.iterator, ws_key_g_layout)
        gf_g = cute.make_tensor(ws_g_factors.iterator, ws_gf_g_layout)

        q_heads = cute.size(q, mode=[1])
        token_extent = cute.size(q, mode=[0])
        if cutlass.const_expr(self.strided_inputs):
            q_g = cute.make_tensor(
                q.iterator,
                cute.make_layout((token_extent, HEAD_SIZE, q_heads), stride=(q.stride[0], 1, q.stride[1])),
            )
            k_g = cute.make_tensor(
                k.iterator,
                cute.make_layout((token_extent, HEAD_SIZE, q_heads), stride=(k.stride[0], 1, k.stride[1])),
            )
        else:
            raw_q_layout = cute.make_layout(
                (token_extent, HEAD_SIZE, q_heads),
                stride=(q_heads * HEAD_SIZE, 1, HEAD_SIZE),
            )
            q_g = cute.make_tensor(q.iterator, raw_q_layout)
            k_g = cute.make_tensor(k.iterator, raw_q_layout)

        v_heads = cute.size(output, mode=[1])
        out_g = cute.make_tensor(
            output.iterator,
            cute.make_layout((token_extent, VALUE_SIZE, v_heads), stride=(v_heads * VALUE_SIZE, 1, VALUE_SIZE)),
        )

        q_atom, q_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), q_g, cute.slice_(qk_layout, (None, None, 0)), (CHUNK_SIZE, HEAD_SIZE)
        )
        k_atom, k_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), k_g, cute.slice_(qk_layout, (None, None, 0)), (CHUNK_SIZE, HEAD_SIZE)
        )
        w_atom, w_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), w_g, cute.slice_(qk_layout, (None, None, 0)), (CHUNK_SIZE, HEAD_SIZE)
        )
        u0_atom, u0_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), u0_g, cute.slice_(u0_layout, (None, None, 0)), (CHUNK_SIZE, self.value_tile)
        )
        aqk_atom, aqk_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), aqk_g, cute.slice_(tok_op_layout, (None, None, 0)), (CHUNK_SIZE, CHUNK_SIZE)
        )
        gf_atom, gf_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), gf_g, cute.slice_(gf_smem_layout, (None, None, 0)), (2, CHUNK_SIZE)
        )
        out_atom, out_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), out_g, cute.slice_(out_layout, (None, None, 0)), (CHUNK_SIZE, self.value_tile)
        )

        q_elems = 1 if self.transition_only else cute.cosize(qk_layout)
        u0_elems = 1 if self.transition_only else cute.cosize(u0_layout)
        aqk_elems = 1 if self.transition_only else cute.cosize(tok_op_layout)
        out_elems = 1 if self.transition_only else cute.cosize(out_layout)
        job_barrier_words = 2 * _K2_JOB_STAGES if self.use_job_pipe else 1
        job_desc_words = _K2_JOB_STAGES * _K2_JOB_FIELDS if self.use_job_pipe else 1

        @cute.struct
        class SharedStorage:
            q_buf: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, q_elems], 1024]
            w_buf: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(qk_layout)], 1024]
            k_buf: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(qk_layout)], 1024]
            u0_buf: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, u0_elems], 1024]
            aqk: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, aqk_elems], 1024]
            out_buf: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, out_elems], 1024]
            gf_buf: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, cute.cosize(gf_smem_layout)], 128]
            in_barriers: cute.struct.MemRange[cutlass.Int64, 2 * self.in_stages]
            out_barriers: cute.struct.MemRange[cutlass.Int64, 2 * self.out_stages]
            job_barriers: cute.struct.MemRange[cutlass.Int64, job_barrier_words]
            scan_mbar: cute.struct.MemRange[cutlass.Int64, 1]
            job_desc: cute.struct.MemRange[cutlass.Int32, job_desc_words]

        self.shared_storage = SharedStorage
        self.kernel(
            q_atom,
            q_tma,
            k_atom,
            k_tma,
            w_atom,
            w_tma,
            u0_atom,
            u0_tma,
            aqk_atom,
            aqk_tma,
            gf_atom,
            gf_tma,
            out_atom,
            out_tma,
            cu_seqlens,
            seq_chunk_offsets,
            initial_state_indices,
            final_state_indices,
            initial_state,
            output,
            final_state,
            num_sequences,
            num_q_heads,
            num_v_heads,
            total_tokens,
            total_chunks,
            scale,
            state_mma,
            tok64_mma,
            qk_layout,
            tok_op_layout,
            u0_layout,
            out_layout,
            gf_smem_layout,
            cont_state,
            control,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self.threads_per_cta, 1, 1),
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        q_atom: cute.CopyAtom,
        q_tma: cute.Tensor,
        k_atom: cute.CopyAtom,
        k_tma: cute.Tensor,
        w_atom: cute.CopyAtom,
        w_tma: cute.Tensor,
        u0_atom: cute.CopyAtom,
        u0_tma: cute.Tensor,
        aqk_atom: cute.CopyAtom,
        aqk_tma: cute.Tensor,
        gf_atom: cute.CopyAtom,
        gf_tma: cute.Tensor,
        out_atom: cute.CopyAtom,
        out_tma: cute.Tensor,
        cu_seqlens: cute.Tensor,
        seq_chunk_offsets: cute.Tensor,
        initial_state_indices: cute.Tensor,
        final_state_indices: cute.Tensor,
        initial_state: cute.Tensor,
        output: cute.Tensor,
        final_state: cute.Tensor,
        num_sequences: cutlass.Int32,
        num_q_heads: cutlass.Int32,
        num_v_heads: cutlass.Int32,
        total_tokens: cutlass.Int32,
        total_chunks: cutlass.Int32,
        scale: cutlass.Float32,
        state_mma: cute.TiledMma,
        tok64_mma: cute.TiledMma,
        qk_layout: cute.ComposedLayout,
        tok_op_layout: cute.ComposedLayout,
        u0_layout: cute.ComposedLayout,
        out_layout: cute.ComposedLayout,
        gf_smem_layout: cute.Layout,
        cont_state: cute.Tensor,
        control: cute.Tensor,
    ) -> None:
        allocator = _SMEM_ALLOCATOR()
        storage = allocator.allocate(self.shared_storage)
        if cutlass.const_expr(self.transition_only):
            tx_bytes = 2 * CHUNK_SIZE * HEAD_SIZE * 2 + 2 * CHUNK_SIZE * 4
        else:
            tx_bytes = (
                3 * CHUNK_SIZE * HEAD_SIZE * 2
                + CHUNK_SIZE * self.value_tile * 2
                + CHUNK_SIZE * CHUNK_SIZE * 2
                + 2 * CHUNK_SIZE * 4
            )
        num_state_wgs = 1 if self.single_state_owner else 2
        in_pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.in_barriers.data_ptr(),
            num_stages=self.in_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, num_state_wgs * (_WARP_GROUP_SIZE // 32)),
            tx_count=tx_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        out_pipe = pipeline.PipelineAsync.create(
            barrier_storage=storage.out_barriers.data_ptr(),
            num_stages=self.out_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, num_state_wgs * _WARP_GROUP_SIZE),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32),
        )
        if cutlass.const_expr(self.use_job_pipe):
            job_pipe = pipeline.PipelineAsync.create(
                barrier_storage=storage.job_barriers.data_ptr(),
                num_stages=_K2_JOB_STAGES,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread,
                    32 + num_state_wgs * _WARP_GROUP_SIZE,
                ),
            )
        thread, _, _ = cute.arch.thread_idx()
        wg = cute.arch.make_warp_uniform(thread // _WARP_GROUP_SIZE)
        if cutlass.const_expr(self.inline_cp_scan):
            if thread == cutlass.Int32(0):
                cute.arch.mbarrier_init(storage.scan_mbar.data_ptr(), cutlass.Int32(_WARP_GROUP_SIZE))
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        if cutlass.const_expr(self.packed_persist):
            jobs = num_sequences * num_v_heads
            job_desc = storage.job_desc.get_tensor(
                cute.make_layout((_K2_JOB_STAGES, _K2_JOB_FIELDS), stride=(_K2_JOB_FIELDS, 1))
            )
            # Keep WG0 register release warpgroup-uniform, then let idle
            # warps 2-3 exit immediately so only active warps run the FIFO.
            if wg == cutlass.Int32(0):
                cute.arch.setmaxregister_decrease(_K2_PRODUCER_REGS_V128)
                if thread < cutlass.Int32(64):
                    self._packed_io_loop(
                        q_atom,
                        q_tma,
                        k_atom,
                        k_tma,
                        w_atom,
                        w_tma,
                        u0_atom,
                        u0_tma,
                        aqk_atom,
                        aqk_tma,
                        gf_atom,
                        gf_tma,
                        out_atom,
                        out_tma,
                        cu_seqlens,
                        seq_chunk_offsets,
                        output,
                        num_sequences,
                        num_q_heads,
                        num_v_heads,
                        qk_layout,
                        tok_op_layout,
                        u0_layout,
                        out_layout,
                        gf_smem_layout,
                        storage,
                        in_pipe,
                        out_pipe,
                        job_pipe,
                        job_desc,
                        jobs,
                        control.iterator,
                    )
            else:
                cute.arch.setmaxregister_increase(_K2_STATE_REGS_V128)
                self._packed_state_loop(
                    initial_state_indices,
                    final_state_indices,
                    initial_state,
                    final_state,
                    scale,
                    state_mma,
                    tok64_mma,
                    qk_layout,
                    tok_op_layout,
                    u0_layout,
                    out_layout,
                    gf_smem_layout,
                    storage,
                    in_pipe,
                    out_pipe,
                    job_pipe,
                    job_desc,
                )
        elif cutlass.const_expr(self.segment_mode):
            job_desc = storage.job_desc.get_tensor(
                cute.make_layout((_K2_JOB_STAGES, _K2_JOB_FIELDS), stride=(_K2_JOB_FIELDS, 1))
            )
            if wg == cutlass.Int32(0):
                cute.arch.setmaxregister_decrease(_K2_PRODUCER_REGS_V64 if self.single_state_owner else _K2_PRODUCER_REGS_V128)
                if thread < cutlass.Int32(64):
                    self._staggered_io_loop(
                        q_atom,
                        q_tma,
                        k_atom,
                        k_tma,
                        w_atom,
                        w_tma,
                        u0_atom,
                        u0_tma,
                        aqk_atom,
                        aqk_tma,
                        gf_atom,
                        gf_tma,
                        out_atom,
                        out_tma,
                        cu_seqlens,
                        seq_chunk_offsets,
                        output,
                        num_sequences,
                        num_q_heads,
                        num_v_heads,
                        total_tokens,
                        total_chunks,
                        qk_layout,
                        tok_op_layout,
                        u0_layout,
                        out_layout,
                        gf_smem_layout,
                        storage,
                        in_pipe,
                        out_pipe,
                        job_pipe,
                        job_desc,
                        control.iterator,
                    )
            else:
                cute.arch.setmaxregister_increase(_K2_STATE_REGS_V64 if self.single_state_owner else _K2_STATE_REGS_V128)
                self._staggered_state_loop(
                    initial_state_indices,
                    final_state_indices,
                    initial_state,
                    final_state,
                    scale,
                    state_mma,
                    tok64_mma,
                    qk_layout,
                    tok_op_layout,
                    u0_layout,
                    out_layout,
                    gf_smem_layout,
                    cont_state,
                    control.iterator,
                    storage,
                    in_pipe,
                    out_pipe,
                    job_pipe,
                    job_desc,
                )
        else:
            self._run_chain(
                q_atom,
                q_tma,
                k_atom,
                k_tma,
                w_atom,
                w_tma,
                u0_atom,
                u0_tma,
                aqk_atom,
                aqk_tma,
                gf_atom,
                gf_tma,
                out_atom,
                out_tma,
                cu_seqlens,
                seq_chunk_offsets,
                initial_state_indices,
                final_state_indices,
                initial_state,
                output,
                final_state,
                num_sequences,
                num_q_heads,
                num_v_heads,
                total_tokens,
                scale,
                state_mma,
                tok64_mma,
                qk_layout,
                tok_op_layout,
                u0_layout,
                out_layout,
                gf_smem_layout,
                storage,
                in_pipe,
                out_pipe,
                wg == cutlass.Int32(0),
                cont_state,
                control,
            )

    @cute.jit
    def _checkpoint4(self, acc, mat, v0, tid, write: cutlass.Constexpr):
        # Private [V slab, group, WG thread, 4]. v0 selects the slab for
        # both V128 (two WGs) and V64 (two independent CTAs).
        # Bypass L1 (.cg -> L2 only) to avoid 32-64 KiB L1 eviction thrash per handoff.
        base_ptr = (mat.iterator + (v0 * cutlass.Int32(HEAD_SIZE) + cutlass.Int32(4) * tid)).align(16)
        addr_i64 = _ptr_to_i64(base_ptr)
        for base in cutlass.range_constexpr(0, cute.size(acc), 4):
            byte_off = base * _WARP_GROUP_SIZE * 4
            if cutlass.const_expr(write):
                _store_global_cg_f32x4(addr_i64, acc[base], acc[base + 1], acc[base + 2], acc[base + 3], byte_off)
            else:
                v0_, v1_, v2_, v3_ = _load_global_cg_f32x4(addr_i64, byte_off)
                acc[base] = v0_
                acc[base + 1] = v1_
                acc[base + 2] = v2_
                acc[base + 3] = v3_

    @cute.jit
    def _load_output_scales(self, k2_gs, token_coords, s_gf, st, scale):
        for gs_pair in cutlass.range_constexpr(8):
            _, gs_t0 = token_coords[4 * gs_pair]
            g0, g1 = _load_gf_pair(s_gf, 0, gs_t0, st)
            if cutlass.const_expr(self.fold_scale):
                k2_gs[2 * gs_pair] = g0
                k2_gs[2 * gs_pair + 1] = g1
            else:
                k2_gs[2 * gs_pair] = g0 * scale
                k2_gs[2 * gs_pair + 1] = g1 * scale

    @cute.jit
    def _launch_state_update(
        self,
        sw_acc: cute.Tensor,
        state_acc: cute.Tensor,
        s_gf: cute.Tensor,
        s_k_ds: cute.Tensor,
        token_coords: cute.Tensor,
        state_mma: cute.TiledMma,
        state_thr,
        st: cutlass.Int32,
        acc_state: bool = True,
    ) -> None:
        # Invalid tail tokens were zeroed above and also have s_gf[1, ti, st] == 0.
        for base in cutlass.range_constexpr(0, cute.size(sw_acc), 4):
            _, ti0 = token_coords[base]
            td0, td1 = _load_gf_pair(s_gf, 1, ti0, st)
            sw_acc[base] = sw_acc[base] * td0
            sw_acc[base + 1] = sw_acc[base + 1] * td1
            sw_acc[base + 2] = sw_acc[base + 2] * td0
            sw_acc[base + 3] = sw_acc[base + 3] * td1
        val_dec_a = _make_acc_into_op(sw_acc, state_mma)

        k_ds_op = state_thr.make_fragment_B(state_thr.partition_B(s_k_ds[None, None, st]))
        _fence_register_fragment(val_dec_a)
        if cutlass.const_expr(acc_state):
            _fence_register_fragment(state_acc)
        warpgroup.fence()
        _wgmma_gemm(state_mma, state_acc, val_dec_a, k_ds_op, acc_state)
        warpgroup.commit_group()

        warpgroup.wait_group(1)

    @cute.jit
    def _run_wy_chunk(
        self,
        in_pipe,
        in_cons,
        out_pipe,
        out_prod,
        s_w: cute.Tensor,
        s_q: cute.Tensor,
        s_k_ds: cute.Tensor,
        s_aqk: cute.Tensor,
        s_gf: cute.Tensor,
        s_u0_wg_vt: cute.Tensor,
        s_out_wg_vt: cute.Tensor,
        state_mma: cute.TiledMma,
        tok64_mma: cute.TiledMma,
        state_thr,
        tok64_thr,
        u0_s2r_copy,
        u0_copy_thr,
        out_r2s_copy,
        out_copy_thr,
        token_coords: cute.Tensor,
        state_acc: cute.Tensor,
        out_acc: cute.Tensor,
        out_src: cute.Tensor,
        scale: cutlass.Float32,
        valid_t: cutlass.Int32,
        zero_first,
        need_update,
        pre_waited: cutlass.Constexpr[bool] = False,
        in_rel=None,
        in_next=None,
        has_prev=False,
        has_next=False,
    ) -> None:
        st = in_cons.index
        # Standard WY recurrence: ONLY 2 serial WGMMA stages per chunk!
        sw_acc = tok64_thr.make_fragment_C(tok64_thr.partition_shape_C((self.state_value_tile, CHUNK_SIZE)))

        if cutlass.const_expr(zero_first is True):
            if cutlass.const_expr(not pre_waited):
                in_pipe.consumer_wait(in_cons, in_pipe.consumer_try_wait(in_cons))
            u0_src_raw = u0_copy_thr.partition_S(s_u0_wg_vt[(None, None, st)])
            u0_src = cute.make_tensor(u0_src_raw.iterator.align(16), u0_src_raw.layout)
            sw_retiled = u0_copy_thr.retile(sw_acc)
            u0_frag = cute.make_fragment_like(sw_retiled, cutlass.BFloat16)
            cute.copy(u0_s2r_copy, u0_src, u0_frag)
            sw_retiled.store(u0_frag.load().to(cutlass.Float32))

            if valid_t < cutlass.Int32(CHUNK_SIZE):
                for base in cutlass.range_constexpr(0, cute.size(sw_acc), 4):
                    _, ti0 = token_coords[base]
                    _, ti1 = token_coords[base + 1]
                    if ti0 >= valid_t:
                        sw_acc[base] = cutlass.Float32(0.0)
                        sw_acc[base + 2] = cutlass.Float32(0.0)
                    if ti1 >= valid_t:
                        sw_acc[base + 1] = cutlass.Float32(0.0)
                        sw_acc[base + 3] = cutlass.Float32(0.0)

            val_new_a = _make_acc_into_op(sw_acc, tok64_mma)
            aqk_op = tok64_thr.make_fragment_B(tok64_thr.partition_B(s_aqk[None, None, st]))
            _fence_register_fragment(val_new_a)
            warpgroup.fence()
            _wgmma_gemm(tok64_mma, out_acc, val_new_a, aqk_op, False)
            warpgroup.commit_group()
            if cutlass.const_expr(pre_waited):
                if has_prev:
                    in_pipe.consumer_release(in_rel)
            cute.arch.sync_warp()

            if cutlass.const_expr(need_update is True):
                self._launch_state_update(sw_acc, state_acc, s_gf, s_k_ds, token_coords, state_mma, state_thr, st, False)
            elif cutlass.const_expr(need_update is False):
                warpgroup.wait_group(0)
            else:
                if need_update:
                    self._launch_state_update(sw_acc, state_acc, s_gf, s_k_ds, token_coords, state_mma, state_thr, st, False)
                else:
                    warpgroup.wait_group(0)
        elif cutlass.const_expr(self.single_state_owner and zero_first is False):
            # V64 zero-bubble o2_acc overlap: SW + O1 -> O2 (separate acc) -> S_update,
            # retiring O1 before packing val_dec_a and loading k2_gs after S_update commit.
            if cutlass.const_expr(pre_waited):
                w_b = tok64_thr.make_fragment_B(tok64_thr.partition_B(s_w[None, None, st]))
                q_b = tok64_thr.make_fragment_B(tok64_thr.partition_B(s_q[None, None, st]))
                state_a = _make_acc_into_op(state_acc, tok64_mma)
                _fence_register_fragment(state_a)
            else:
                ready = in_pipe.consumer_try_wait(in_cons)
                w_b = tok64_thr.make_fragment_B(tok64_thr.partition_B(s_w[None, None, st]))
                q_b = tok64_thr.make_fragment_B(tok64_thr.partition_B(s_q[None, None, st]))
                state_a = _make_acc_into_op(state_acc, tok64_mma)
                _fence_register_fragment(state_a)
                in_pipe.consumer_wait(in_cons, ready)
            warpgroup.fence()
            _wgmma_gemm(tok64_mma, sw_acc, state_a, w_b, False)
            warpgroup.commit_group()
            _wgmma_gemm(tok64_mma, out_acc, state_a, q_b, False)
            warpgroup.commit_group()
            if cutlass.const_expr(pre_waited):
                if has_prev:
                    in_pipe.consumer_release(in_rel)

            if cutlass.const_expr(need_update is True):
                chunk_decay = s_gf[cutlass.Int32(0), valid_t - cutlass.Int32(1), st]
                if cutlass.const_expr(self.fold_scale):
                    chunk_decay = chunk_decay * scale
                for dec_i in cutlass.range(cute.size(state_acc), unroll_full=True):
                    state_acc[dec_i] = state_acc[dec_i] * chunk_decay
            elif cutlass.const_expr(need_update is not False):
                if need_update:
                    chunk_decay = s_gf[cutlass.Int32(0), valid_t - cutlass.Int32(1), st]
                    if cutlass.const_expr(self.fold_scale):
                        chunk_decay = chunk_decay * scale
                    for dec_i in cutlass.range(cute.size(state_acc), unroll_full=True):
                        state_acc[dec_i] = state_acc[dec_i] * chunk_decay

            u0_src_raw = u0_copy_thr.partition_S(s_u0_wg_vt[(None, None, st)])
            u0_src = cute.make_tensor(u0_src_raw.iterator.align(16), u0_src_raw.layout)
            sw_retiled = u0_copy_thr.retile(sw_acc)
            u0_frag = cute.make_fragment_like(sw_retiled, cutlass.BFloat16)
            cute.copy(u0_s2r_copy, u0_src, u0_frag)
            warpgroup.wait_group(1)
            sw_retiled.store(u0_frag.load().to(cutlass.Float32) - sw_retiled.load())

            if valid_t < cutlass.Int32(CHUNK_SIZE):
                for base in cutlass.range_constexpr(0, cute.size(sw_acc), 4):
                    _, ti0 = token_coords[base]
                    _, ti1 = token_coords[base + 1]
                    if ti0 >= valid_t:
                        sw_acc[base] = cutlass.Float32(0.0)
                        sw_acc[base + 2] = cutlass.Float32(0.0)
                    if ti1 >= valid_t:
                        sw_acc[base + 1] = cutlass.Float32(0.0)
                        sw_acc[base + 3] = cutlass.Float32(0.0)

            if cutlass.const_expr(need_update is True):
                val_new_a = _make_acc_into_op(sw_acc, tok64_mma)
                aqk_op = tok64_thr.make_fragment_B(tok64_thr.partition_B(s_aqk[None, None, st]))
                _fence_register_fragment(val_new_a)
                for base in cutlass.range_constexpr(0, cute.size(sw_acc), 4):
                    _, ti0 = token_coords[base]
                    td0, td1 = _load_gf_pair(s_gf, 1, ti0, st)
                    sw_acc[base] = sw_acc[base] * td0
                    sw_acc[base + 1] = sw_acc[base + 1] * td1
                    sw_acc[base + 2] = sw_acc[base + 2] * td0
                    sw_acc[base + 3] = sw_acc[base + 3] * td1
                val_dec_a = _make_acc_into_op(sw_acc, state_mma)
                k_ds_op = state_thr.make_fragment_B(state_thr.partition_B(s_k_ds[None, None, st]))
                _fence_register_fragment(val_dec_a)
                _fence_register_fragment(state_acc)
                o2_acc = tok64_thr.make_fragment_C(tok64_thr.partition_shape_C((self.state_value_tile, CHUNK_SIZE)))
                warpgroup.fence()
                _wgmma_gemm(tok64_mma, o2_acc, val_new_a, aqk_op, False)
                warpgroup.commit_group()
                _wgmma_gemm(state_mma, state_acc, val_dec_a, k_ds_op, True)
                warpgroup.commit_group()
                warpgroup.wait_group(2)
                k2_gs = cute.make_rmem_tensor((16,), cutlass.Float32)
                self._load_output_scales(k2_gs, token_coords, s_gf, st, scale)
                warpgroup.wait_group(1)
            elif cutlass.const_expr(need_update is False):
                val_new_a = _make_acc_into_op(sw_acc, tok64_mma)
                aqk_op = tok64_thr.make_fragment_B(tok64_thr.partition_B(s_aqk[None, None, st]))
                _fence_register_fragment(val_new_a)
                o2_acc = tok64_thr.make_fragment_C(tok64_thr.partition_shape_C((self.state_value_tile, CHUNK_SIZE)))
                warpgroup.fence()
                _wgmma_gemm(tok64_mma, o2_acc, val_new_a, aqk_op, False)
                warpgroup.commit_group()
                warpgroup.wait_group(1)
                k2_gs = cute.make_rmem_tensor((16,), cutlass.Float32)
                self._load_output_scales(k2_gs, token_coords, s_gf, st, scale)
                warpgroup.wait_group(0)
            else:
                val_new_a = _make_acc_into_op(sw_acc, tok64_mma)
                aqk_op = tok64_thr.make_fragment_B(tok64_thr.partition_B(s_aqk[None, None, st]))
                _fence_register_fragment(val_new_a)
                o2_acc = tok64_thr.make_fragment_C(tok64_thr.partition_shape_C((self.state_value_tile, CHUNK_SIZE)))
                k2_gs = cute.make_rmem_tensor((16,), cutlass.Float32)
                if need_update:
                    for base in cutlass.range_constexpr(0, cute.size(sw_acc), 4):
                        _, ti0 = token_coords[base]
                        td0, td1 = _load_gf_pair(s_gf, 1, ti0, st)
                        sw_acc[base] = sw_acc[base] * td0
                        sw_acc[base + 1] = sw_acc[base + 1] * td1
                        sw_acc[base + 2] = sw_acc[base + 2] * td0
                        sw_acc[base + 3] = sw_acc[base + 3] * td1
                    val_dec_a = _make_acc_into_op(sw_acc, state_mma)
                    k_ds_op = state_thr.make_fragment_B(state_thr.partition_B(s_k_ds[None, None, st]))
                    _fence_register_fragment(val_dec_a)
                    _fence_register_fragment(state_acc)
                    warpgroup.fence()
                    _wgmma_gemm(tok64_mma, o2_acc, val_new_a, aqk_op, False)
                    warpgroup.commit_group()
                    _wgmma_gemm(state_mma, state_acc, val_dec_a, k_ds_op, True)
                    warpgroup.commit_group()
                    warpgroup.wait_group(2)
                    self._load_output_scales(k2_gs, token_coords, s_gf, st, scale)
                    warpgroup.wait_group(1)
                else:
                    warpgroup.fence()
                    _wgmma_gemm(tok64_mma, o2_acc, val_new_a, aqk_op, False)
                    warpgroup.commit_group()
                    warpgroup.wait_group(1)
                    self._load_output_scales(k2_gs, token_coords, s_gf, st, scale)
                    warpgroup.wait_group(0)

            for base in cutlass.range_constexpr(0, cute.size(out_acc), 4):
                gs0 = k2_gs[base // 2]
                gs1 = k2_gs[base // 2 + 1]
                out_acc[base] = out_acc[base] * gs0 + o2_acc[base]
                out_acc[base + 1] = out_acc[base + 1] * gs1 + o2_acc[base + 1]
                out_acc[base + 2] = out_acc[base + 2] * gs0 + o2_acc[base + 2]
                out_acc[base + 3] = out_acc[base + 3] * gs1 + o2_acc[base + 3]
        else:
            if cutlass.const_expr(zero_first is False):
                # Issue try_wait, form SMEM descriptors, and pack S -> BF16 while TMA finishes.
                if cutlass.const_expr(pre_waited):
                    w_b = tok64_thr.make_fragment_B(tok64_thr.partition_B(s_w[None, None, st]))
                    q_b = tok64_thr.make_fragment_B(tok64_thr.partition_B(s_q[None, None, st]))
                    state_a = _make_acc_into_op(state_acc, tok64_mma)
                    _fence_register_fragment(state_a)
                else:
                    ready = in_pipe.consumer_try_wait(in_cons)
                    w_b = tok64_thr.make_fragment_B(tok64_thr.partition_B(s_w[None, None, st]))
                    q_b = tok64_thr.make_fragment_B(tok64_thr.partition_B(s_q[None, None, st]))
                    state_a = _make_acc_into_op(state_acc, tok64_mma)
                    _fence_register_fragment(state_a)
                    in_pipe.consumer_wait(in_cons, ready)
                warpgroup.fence()
                _wgmma_gemm(tok64_mma, sw_acc, state_a, w_b, False)
                warpgroup.commit_group()
                _wgmma_gemm(tok64_mma, out_acc, state_a, q_b, False)
                warpgroup.commit_group()
                if cutlass.const_expr(pre_waited):
                    if has_prev:
                        in_pipe.consumer_release(in_rel)

                if cutlass.const_expr(need_update is True):
                    chunk_decay = s_gf[cutlass.Int32(0), valid_t - cutlass.Int32(1), st]
                    if cutlass.const_expr(self.fold_scale):
                        chunk_decay = chunk_decay * scale
                    for dec_i in cutlass.range(cute.size(state_acc), unroll_full=True):
                        state_acc[dec_i] = state_acc[dec_i] * chunk_decay
                elif cutlass.const_expr(need_update is not False):
                    if need_update:
                        chunk_decay = s_gf[cutlass.Int32(0), valid_t - cutlass.Int32(1), st]
                        if cutlass.const_expr(self.fold_scale):
                            chunk_decay = chunk_decay * scale
                        for dec_i in cutlass.range(cute.size(state_acc), unroll_full=True):
                            state_acc[dec_i] = state_acc[dec_i] * chunk_decay

                if cutlass.const_expr(not self.early_u0):
                    warpgroup.wait_group(1)
            else:
                if zero_first:
                    if cutlass.const_expr(not pre_waited):
                        in_pipe.consumer_wait(in_cons, in_pipe.consumer_try_wait(in_cons))
                    if cutlass.const_expr(pre_waited):
                        if has_prev:
                            in_pipe.consumer_release(in_rel)
                    out_acc.fill(0.0)
                    sw_acc.fill(0.0)
                else:
                    # Issue try_wait, form SMEM descriptors, and pack S -> BF16 while TMA finishes.
                    if cutlass.const_expr(pre_waited):
                        w_b = tok64_thr.make_fragment_B(tok64_thr.partition_B(s_w[None, None, st]))
                        q_b = tok64_thr.make_fragment_B(tok64_thr.partition_B(s_q[None, None, st]))
                        state_a = _make_acc_into_op(state_acc, tok64_mma)
                        _fence_register_fragment(state_a)
                    else:
                        ready = in_pipe.consumer_try_wait(in_cons)
                        w_b = tok64_thr.make_fragment_B(tok64_thr.partition_B(s_w[None, None, st]))
                        q_b = tok64_thr.make_fragment_B(tok64_thr.partition_B(s_q[None, None, st]))
                        state_a = _make_acc_into_op(state_acc, tok64_mma)
                        _fence_register_fragment(state_a)
                        in_pipe.consumer_wait(in_cons, ready)
                    warpgroup.fence()
                    _wgmma_gemm(tok64_mma, sw_acc, state_a, w_b, False)
                    warpgroup.commit_group()
                    _wgmma_gemm(tok64_mma, out_acc, state_a, q_b, False)
                    warpgroup.commit_group()
                    if cutlass.const_expr(pre_waited):
                        if has_prev:
                            in_pipe.consumer_release(in_rel)

                    if cutlass.const_expr(need_update is True):
                        chunk_decay = s_gf[cutlass.Int32(0), valid_t - cutlass.Int32(1), st]
                        if cutlass.const_expr(self.fold_scale):
                            chunk_decay = chunk_decay * scale
                        for dec_i in cutlass.range(cute.size(state_acc), unroll_full=True):
                            state_acc[dec_i] = state_acc[dec_i] * chunk_decay
                    elif cutlass.const_expr(need_update is not False):
                        if need_update:
                            chunk_decay = s_gf[cutlass.Int32(0), valid_t - cutlass.Int32(1), st]
                            if cutlass.const_expr(self.fold_scale):
                                chunk_decay = chunk_decay * scale
                            for dec_i in cutlass.range(cute.size(state_acc), unroll_full=True):
                                state_acc[dec_i] = state_acc[dec_i] * chunk_decay

                    if cutlass.const_expr(not self.early_u0):
                        warpgroup.wait_group(1)

            u0_src_raw = u0_copy_thr.partition_S(s_u0_wg_vt[(None, None, st)])
            u0_src = cute.make_tensor(u0_src_raw.iterator.align(16), u0_src_raw.layout)
            sw_retiled = u0_copy_thr.retile(sw_acc)
            u0_frag = cute.make_fragment_like(sw_retiled, cutlass.BFloat16)
            cute.copy(u0_s2r_copy, u0_src, u0_frag)
            if cutlass.const_expr(self.early_u0):
                # LdMatrix targets a distinct fragment. Only the
                # subtraction below needs the completed SW accumulator.
                if cutlass.const_expr(zero_first is False):
                    warpgroup.wait_group(1)
                else:
                    if not zero_first:
                        warpgroup.wait_group(1)
            sw_retiled.store(u0_frag.load().to(cutlass.Float32) - sw_retiled.load())

            if cutlass.const_expr(self.single_state_owner):
                k2_gs = cute.make_rmem_tensor((16,), cutlass.Float32)
                self._load_output_scales(k2_gs, token_coords, s_gf, st, scale)
            else:
                # Prefetch first 4 pairs (8 FP32 regs) into O1's shadow after u0_frag dies
                # to hide LDS.64 latency while keeping V128 <= 232 regs with zero spills.
                gf_pre = cute.make_rmem_tensor((8,), cutlass.Float32)
                for gs_pair in cutlass.range_constexpr(4):
                    _, gs_t0 = token_coords[4 * gs_pair]
                    g0, g1 = _load_gf_pair(s_gf, 0, gs_t0, st)
                    if cutlass.const_expr(self.fold_scale):
                        gf_pre[2 * gs_pair] = g0
                        gf_pre[2 * gs_pair + 1] = g1
                    else:
                        gf_pre[2 * gs_pair] = g0 * scale
                        gf_pre[2 * gs_pair + 1] = g1 * scale

            if cutlass.const_expr(self.early_val_new):
                if valid_t < cutlass.Int32(CHUNK_SIZE):
                    for base in cutlass.range_constexpr(0, cute.size(sw_acc), 4):
                        _, ti0 = token_coords[base]
                        _, ti1 = token_coords[base + 1]
                        if ti0 >= valid_t:
                            sw_acc[base] = cutlass.Float32(0.0)
                            sw_acc[base + 2] = cutlass.Float32(0.0)
                        if ti1 >= valid_t:
                            sw_acc[base + 1] = cutlass.Float32(0.0)
                            sw_acc[base + 3] = cutlass.Float32(0.0)

                # Overlap U BF16 packing and A_qk descriptor formation into O1's shadow
                # right after u0_frag dies.
                val_new_a = _make_acc_into_op(sw_acc, tok64_mma)
                aqk_op = tok64_thr.make_fragment_B(tok64_thr.partition_B(s_aqk[None, None, st]))
                _fence_register_fragment(val_new_a)
                if cutlass.const_expr(self.single_state_owner):
                    cute.arch.sync_warp()

            if cutlass.const_expr(zero_first is False):
                warpgroup.wait_group(0)
            else:
                if not zero_first:
                    warpgroup.wait_group(0)

            if cutlass.const_expr(not self.single_state_owner):
                # O1 has retired and state_a's 32 regs are dead; issue the remaining 4 LDS.64
                # pairs back-to-back so the first half of the scaling loop hides their latency.
                gf_post = cute.make_rmem_tensor((8,), cutlass.Float32)
                for gs_pair in cutlass.range_constexpr(4):
                    _, gs_t0 = token_coords[16 + 4 * gs_pair]
                    g0, g1 = _load_gf_pair(s_gf, 0, gs_t0, st)
                    gf_post[2 * gs_pair] = g0
                    gf_post[2 * gs_pair + 1] = g1

            # K1 already zeros ws_g_factors[..., 0, t] for t >= valid_t and
            # _store_output_tail only writes rows < valid_t, so scaling is branchless.
            for base in cutlass.range_constexpr(0, cute.size(out_acc), 4):
                if cutlass.const_expr(self.single_state_owner):
                    gs0 = k2_gs[base // 2]
                    gs1 = k2_gs[base // 2 + 1]
                elif cutlass.const_expr(base < 16):
                    gs0 = gf_pre[base // 2]
                    gs1 = gf_pre[base // 2 + 1]
                else:
                    gs0 = gf_post[(base - 16) // 2]
                    gs1 = gf_post[(base - 16) // 2 + 1]
                    if cutlass.const_expr(not self.fold_scale):
                        gs0 = gs0 * scale
                        gs1 = gs1 * scale
                out_acc[base] = out_acc[base] * gs0
                out_acc[base + 1] = out_acc[base + 1] * gs1
                out_acc[base + 2] = out_acc[base + 2] * gs0
                out_acc[base + 3] = out_acc[base + 3] * gs1

            if cutlass.const_expr(not self.early_val_new):
                if valid_t < cutlass.Int32(CHUNK_SIZE):
                    for base in cutlass.range_constexpr(0, cute.size(sw_acc), 4):
                        _, ti0 = token_coords[base]
                        _, ti1 = token_coords[base + 1]
                        if ti0 >= valid_t:
                            sw_acc[base] = cutlass.Float32(0.0)
                            sw_acc[base + 2] = cutlass.Float32(0.0)
                        if ti1 >= valid_t:
                            sw_acc[base + 1] = cutlass.Float32(0.0)
                            sw_acc[base + 3] = cutlass.Float32(0.0)
                val_new_a = _make_acc_into_op(sw_acc, tok64_mma)
                aqk_op = tok64_thr.make_fragment_B(tok64_thr.partition_B(s_aqk[None, None, st]))
                _fence_register_fragment(val_new_a)

            # Stage 2: Launch O += U @ A_qk^T FIRST so tail-decay scaling overlaps with O2 WGMMA!
            _fence_register_fragment(out_acc)
            warpgroup.fence()
            _wgmma_gemm(tok64_mma, out_acc, val_new_a, aqk_op, True)
            warpgroup.commit_group()
            cute.arch.sync_warp()

            if cutlass.const_expr(need_update is True):
                self._launch_state_update(sw_acc, state_acc, s_gf, s_k_ds, token_coords, state_mma, state_thr, st)
            elif cutlass.const_expr(need_update is False):
                # Only O2 was committed. Retire it before reading out_acc.
                warpgroup.wait_group(0)
            else:
                if need_update:
                    self._launch_state_update(sw_acc, state_acc, s_gf, s_k_ds, token_coords, state_mma, state_thr, st)
                else:
                    # Only O2 was committed. Retire it before reading out_acc.
                    warpgroup.wait_group(0)

        out_pub = cute.make_fragment_like(out_src, cutlass.BFloat16)
        if cutlass.const_expr(self.early_val_new):
            out_pub.store(out_src.load().to(cutlass.BFloat16))
            out_pipe.producer_acquire(out_prod)
        else:
            out_pipe.producer_acquire(out_prod)
            out_pub.store(out_src.load().to(cutlass.BFloat16))
        out_dst_raw = out_copy_thr.partition_D(s_out_wg_vt[(None, None, out_prod.index)])
        out_dst = cute.make_tensor(out_dst_raw.iterator.align(16), out_dst_raw.layout)
        cute.copy(out_r2s_copy, out_pub, out_dst)
        cute.arch.fence_proxy("async.shared", space="cta")
        out_pipe.producer_commit(out_prod)
        if cutlass.const_expr(pre_waited):
            if has_next:
                in_pipe.consumer_wait(in_next, in_pipe.consumer_try_wait(in_next))
        if cutlass.const_expr(need_update is True):
            warpgroup.wait_group(0)
        elif cutlass.const_expr(need_update is not False):
            if need_update:
                warpgroup.wait_group(0)

    @cute.jit
    def _packed_io_loop(
        self,
        q_atom: cute.CopyAtom,
        q_tma: cute.Tensor,
        k_atom: cute.CopyAtom,
        k_tma: cute.Tensor,
        w_atom: cute.CopyAtom,
        w_tma: cute.Tensor,
        u0_atom: cute.CopyAtom,
        u0_tma: cute.Tensor,
        aqk_atom: cute.CopyAtom,
        aqk_tma: cute.Tensor,
        gf_atom: cute.CopyAtom,
        gf_tma: cute.Tensor,
        out_atom: cute.CopyAtom,
        out_tma: cute.Tensor,
        cu_seqlens: cute.Tensor,
        seq_chunk_offsets: cute.Tensor,
        output: cute.Tensor,
        num_sequences: cutlass.Int32,
        num_q_heads: cutlass.Int32,
        num_v_heads: cutlass.Int32,
        qk_layout: cute.ComposedLayout,
        tok_op_layout: cute.ComposedLayout,
        u0_layout: cute.ComposedLayout,
        out_layout: cute.ComposedLayout,
        gf_smem_layout: cute.Layout,
        storage,
        in_pipe,
        out_pipe,
        job_pipe,
        job_desc: cute.Tensor,
        jobs: cutlass.Int32,
        counter: cute.Pointer,
    ) -> None:
        thread, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(thread // 32)
        lane_idx = thread % cutlass.Int32(32)
        bid, _, _ = cute.arch.block_idx()
        grid_size, _, _ = cute.arch.grid_dim()

        if warp_idx == cutlass.Int32(0):
            s_w = storage.w_buf.get_tensor(qk_layout.outer, swizzle=qk_layout.inner)
            s_k_sd = storage.k_buf.get_tensor(qk_layout.outer, swizzle=qk_layout.inner)
            s_q = storage.q_buf.get_tensor(qk_layout.outer, swizzle=qk_layout.inner)
            s_u0 = storage.u0_buf.get_tensor(u0_layout.outer, swizzle=u0_layout.inner)
            s_aqk = storage.aqk.get_tensor(tok_op_layout.outer, swizzle=tok_op_layout.inner)
            s_gf = storage.gf_buf.get_tensor(gf_smem_layout)

            w_smem, w_gmem = cpasync.tma_partition(
                w_atom,
                0,
                cute.make_layout(1),
                cute.group_modes(s_w, 0, 2),
                cute.group_modes(cute.local_tile(w_tma, (CHUNK_SIZE, HEAD_SIZE), (0, 0, None)), 0, 2),
            )
            u0_smem, u0_gmem = cpasync.tma_partition(
                u0_atom,
                0,
                cute.make_layout(1),
                cute.group_modes(s_u0, 0, 2),
                cute.group_modes(cute.local_tile(u0_tma, (CHUNK_SIZE, VALUE_SIZE), (0, 0, None)), 0, 2),
            )
            aqk_smem, aqk_gmem = cpasync.tma_partition(
                aqk_atom,
                0,
                cute.make_layout(1),
                cute.group_modes(s_aqk, 0, 2),
                cute.group_modes(cute.local_tile(aqk_tma, (CHUNK_SIZE, CHUNK_SIZE), (0, 0, None)), 0, 2),
            )
            gf_smem, gf_gmem = cpasync.tma_partition(
                gf_atom,
                0,
                cute.make_layout(1),
                cute.group_modes(s_gf, 0, 2),
                cute.group_modes(cute.local_tile(gf_tma, (2, CHUNK_SIZE), (0, 0, None)), 0, 2),
            )

            group_size = num_v_heads // num_q_heads
            in_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.in_stages)
            job_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, _K2_JOB_STAGES)
            job = bid
            running = cutlass.Boolean(True)
            while running:
                job_pipe.producer_acquire(job_prod)
                slot = job_prod.index
                if lane_idx == cutlass.Int32(0):
                    if job < jobs:
                        raw_seq = job // num_v_heads
                        v_h = job - raw_seq * num_v_heads
                        q_h = v_h // group_size
                        seq = raw_seq
                        if cutlass.const_expr(self.length_ranked_sequence_order):
                            seq = _precomputed_lpt32_sequence(seq_chunk_offsets, raw_seq, num_sequences)
                        s_start = cutlass.Int32(cu_seqlens[seq])
                        s_end = cutlass.Int32(cu_seqlens[seq + cutlass.Int32(1)])
                        c_base = cutlass.Int32(seq_chunk_offsets[seq])
                        s_chunks = (s_end - s_start - cutlass.Int32(1)) // cutlass.Int32(CHUNK_SIZE) + cutlass.Int32(1)
                        job_desc[slot, 0] = seq
                        job_desc[slot, 1] = v_h
                        job_desc[slot, 2] = q_h
                        job_desc[slot, 3] = s_start
                        job_desc[slot, 4] = s_end
                        job_desc[slot, 5] = c_base
                        job_desc[slot, 6] = s_chunks
                    else:
                        job_desc[slot, 6] = cutlass.Int32(-1)
                cute.arch.sync_warp()
                seq_chunks = job_desc[slot, 6]
                running = seq_chunks > cutlass.Int32(0)
                v_head = cutlass.Int32(0)
                q_head = cutlass.Int32(0)
                seq_start = cutlass.Int32(0)
                chunk_base = cutlass.Int32(0)
                if running:
                    v_head = job_desc[slot, 1]
                    q_head = job_desc[slot, 2]
                    seq_start = job_desc[slot, 3]
                    chunk_base = job_desc[slot, 5]
                job_pipe.producer_commit(job_prod)
                job_prod.advance()

                if running:
                    for step in cutlass.range(seq_chunks, unroll=1):
                        g_chunk = chunk_base + step
                        vh_idx = g_chunk * num_v_heads + v_head
                        c_start = seq_start + step * cutlass.Int32(CHUNK_SIZE)
                        k_view = cute.domain_offset((c_start, cutlass.Int32(0), cutlass.Int32(0)), k_tma)
                        k_tile = cute.zipped_divide(k_view[None, None, q_head], (CHUNK_SIZE, HEAD_SIZE))[
                            ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
                        ]
                        q_view = cute.domain_offset((c_start, cutlass.Int32(0), cutlass.Int32(0)), q_tma)
                        q_tile = cute.zipped_divide(q_view[None, None, q_head], (CHUNK_SIZE, HEAD_SIZE))[
                            ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
                        ]
                        st = in_prod.index
                        k_s, k_g_p = cpasync.tma_partition(
                            k_atom,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(s_k_sd[None, None, st], 0, 2),
                            cute.group_modes(k_tile, 0, 2),
                        )
                        q_s, q_g_p = cpasync.tma_partition(
                            q_atom,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(s_q[None, None, st], 0, 2),
                            cute.group_modes(q_tile, 0, 2),
                        )
                        in_pipe.producer_acquire(in_prod)
                        bar = in_pipe.producer_get_barrier(in_prod)
                        cute.copy(k_atom, k_g_p, k_s, tma_bar_ptr=bar)
                        cute.copy(w_atom, w_gmem[(None, vh_idx)], w_smem[(None, st)], tma_bar_ptr=bar)
                        cute.copy(gf_atom, gf_gmem[(None, vh_idx)], gf_smem[(None, st)], tma_bar_ptr=bar)
                        cute.copy(q_atom, q_g_p, q_s, tma_bar_ptr=bar)
                        cute.copy(u0_atom, u0_gmem[(None, vh_idx)], u0_smem[(None, st)], tma_bar_ptr=bar)
                        cute.copy(aqk_atom, aqk_gmem[(None, vh_idx)], aqk_smem[(None, st)], tma_bar_ptr=bar)
                        in_pipe.producer_commit(in_prod)
                        in_prod.advance()
                    if lane_idx == cutlass.Int32(0):
                        job = grid_size + _inc(counter)
        else:
            s_out = storage.out_buf.get_tensor(out_layout.outer, swizzle=out_layout.inner)
            out_wait = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.out_stages)
            out_rel = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.out_stages)
            store_pipe = pipeline.PipelineTmaStore.create(
                num_stages=self.out_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            )
            tma_in_flight = cutlass.Int32(0)
            job_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, _K2_JOB_STAGES)
            running = cutlass.Boolean(True)
            while running:
                job_pipe.consumer_wait(job_cons)
                slot = job_cons.index
                seq_chunks = job_desc[slot, 6]
                running = seq_chunks > cutlass.Int32(0)
                v_head = cutlass.Int32(0)
                seq_start = cutlass.Int32(0)
                seq_end = cutlass.Int32(0)
                if running:
                    v_head = job_desc[slot, 1]
                    seq_start = job_desc[slot, 3]
                    seq_end = job_desc[slot, 4]
                job_pipe.consumer_release(job_cons)
                job_cons.advance()

                if running:
                    for lc in cutlass.range(seq_chunks, unroll=1):
                        c_start = seq_start + lc * cutlass.Int32(CHUNK_SIZE)
                        valid_t = cutlass.Int32(CHUNK_SIZE)
                        if lc + cutlass.Int32(1) == seq_chunks:
                            valid_t = seq_end - c_start

                        out_pipe.consumer_wait(out_wait)
                        if valid_t == cutlass.Int32(CHUNK_SIZE):
                            o_view = cute.domain_offset((c_start, cutlass.Int32(0), cutlass.Int32(0)), out_tma)
                            o_tile = cute.zipped_divide(o_view[None, None, v_head], (CHUNK_SIZE, VALUE_SIZE))[
                                ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
                            ]
                            o_smem, o_gmem = cpasync.tma_partition(
                                out_atom,
                                0,
                                cute.make_layout(1),
                                cute.group_modes(s_out[None, None, out_wait.index], 0, 2),
                                cute.group_modes(o_tile, 0, 2),
                            )
                            cute.arch.fence_view_async_shared()
                            cute.copy(out_atom, o_smem, o_gmem)
                            store_pipe.producer_commit()
                            if tma_in_flight > cutlass.Int32(0):
                                store_pipe.producer_acquire()
                                cute.arch.sync_warp()
                                out_pipe.consumer_release(out_rel)
                                out_rel.advance()
                            else:
                                tma_in_flight = cutlass.Int32(1)
                        else:
                            if tma_in_flight > cutlass.Int32(0):
                                store_pipe.producer_tail()
                                cute.arch.sync_warp()
                                out_pipe.consumer_release(out_rel)
                                out_rel.advance()
                                tma_in_flight = cutlass.Int32(0)
                            _store_output_tail(
                                s_out,
                                output,
                                out_wait.index,
                                c_start,
                                valid_t,
                                v_head,
                                cutlass.Int32(0),
                                lane_idx,
                                VALUE_SIZE,
                            )
                            cute.arch.sync_warp()
                            out_pipe.consumer_release(out_rel)
                            out_rel.advance()
                        out_wait.advance()

            if tma_in_flight > cutlass.Int32(0):
                store_pipe.producer_tail()
                cute.arch.sync_warp()
                out_pipe.consumer_release(out_rel)
                out_rel.advance()

    @cute.jit
    def _packed_state_loop(
        self,
        initial_state_indices: cute.Tensor,
        final_state_indices: cute.Tensor,
        initial_state: cute.Tensor,
        final_state: cute.Tensor,
        scale: cutlass.Float32,
        state_mma: cute.TiledMma,
        tok64_mma: cute.TiledMma,
        qk_layout: cute.ComposedLayout,
        tok_op_layout: cute.ComposedLayout,
        u0_layout: cute.ComposedLayout,
        out_layout: cute.ComposedLayout,
        gf_smem_layout: cute.Layout,
        storage,
        in_pipe,
        out_pipe,
        job_pipe,
        job_desc: cute.Tensor,
    ) -> None:
        thread, _, _ = cute.arch.thread_idx()
        wg = cute.arch.make_warp_uniform(thread // _WARP_GROUP_SIZE)
        tid = thread - wg * _WARP_GROUP_SIZE
        state_slab = wg - cutlass.Int32(1)
        state_v_start = state_slab * cutlass.Int32(self.state_value_tile)

        s_w = storage.w_buf.get_tensor(qk_layout.outer, swizzle=qk_layout.inner)
        k_ds_layout = cute.select(qk_layout, [1, 0, 2])
        s_k_ds = storage.k_buf.get_tensor(k_ds_layout.outer, swizzle=k_ds_layout.inner)
        s_q = storage.q_buf.get_tensor(qk_layout.outer, swizzle=qk_layout.inner)
        u0_vt_layout = cute.select(u0_layout, [1, 0, 2])
        s_u0_vt = storage.u0_buf.get_tensor(u0_vt_layout.outer, swizzle=u0_vt_layout.inner)
        s_aqk = storage.aqk.get_tensor(tok_op_layout.outer, swizzle=tok_op_layout.inner)
        out_vt_layout = cute.select(out_layout, [1, 0, 2])
        s_out_vt = storage.out_buf.get_tensor(out_vt_layout.outer, swizzle=out_vt_layout.inner)
        s_gf = storage.gf_buf.get_tensor(gf_smem_layout)

        state_thr = state_mma.get_slice(tid)
        tok64_thr = tok64_mma.get_slice(tid)
        token_coords = tok64_thr.partition_C(cute.make_identity_tensor((self.state_value_tile, CHUNK_SIZE)))
        if cutlass.const_expr(self.has_initial_state or self.store_final_state):
            state_coords = state_thr.partition_C(cute.make_identity_tensor((self.state_value_tile, HEAD_SIZE)))
        state_acc = state_thr.make_fragment_C(state_thr.partition_shape_C((self.state_value_tile, HEAD_SIZE)))

        u0_s2r_atom = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4),
            cutlass.BFloat16,
        )
        u0_s2r_copy = cute.make_tiled_copy_C(u0_s2r_atom, tok64_mma)
        u0_copy_thr = u0_s2r_copy.get_slice(tid)
        s_u0_wg_vt = cute.local_tile(s_u0_vt, (self.state_value_tile, CHUNK_SIZE), (state_slab, 0, None))

        out_r2s_atom = cute.make_copy_atom(
            warp.StMatrix8x8x16bOp(transpose=True, num_matrices=4),
            cutlass.BFloat16,
        )
        out_r2s_copy = cute.make_tiled_copy_C(out_r2s_atom, tok64_mma)
        out_copy_thr = out_r2s_copy.get_slice(tid)
        s_out_wg_vt = cute.local_tile(s_out_vt, (self.state_value_tile, CHUNK_SIZE), (state_slab, 0, None))

        out_acc = tok64_thr.make_fragment_C(tok64_thr.partition_shape_C((self.state_value_tile, CHUNK_SIZE)))
        out_src = out_copy_thr.retile(out_acc)

        in_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.in_stages)
        out_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.out_stages)
        job_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, _K2_JOB_STAGES)
        running = cutlass.Boolean(True)
        while running:
            job_pipe.consumer_wait(job_cons)
            slot = job_cons.index
            seq_chunks = job_desc[slot, 6]
            running = seq_chunks > cutlass.Int32(0)
            seq = cutlass.Int32(0)
            v_head = cutlass.Int32(0)
            seq_start = cutlass.Int32(0)
            seq_end = cutlass.Int32(0)
            if running:
                seq = job_desc[slot, 0]
                v_head = job_desc[slot, 1]
                seq_start = job_desc[slot, 3]
                seq_end = job_desc[slot, 4]
            job_pipe.consumer_release(job_cons)
            job_cons.advance()

            if running:
                if cutlass.const_expr(self.has_initial_state):
                    init_slot = seq
                    has_valid_init = cutlass.Boolean(True)
                    if cutlass.const_expr(self.use_initial_state_indices):
                        init_slot = cutlass.Int32(initial_state_indices[seq])
                        has_valid_init = init_slot >= cutlass.Int32(0)
                    if has_valid_init:
                        _load_state_cs_f32x2(state_acc, state_coords, initial_state, init_slot, v_head, state_v_start)
                    else:
                        state_acc.fill(0.0)
                else:
                    state_acc.fill(0.0)

                last_valid = seq_end - (seq_start + (seq_chunks - cutlass.Int32(1)) * cutlass.Int32(CHUNK_SIZE))
                peel_first = not self.single_state_owner and not self.has_initial_state
                peel_last = not self.single_state_owner and not self.store_final_state
                if cutlass.const_expr(peel_first or peel_last):
                    if seq_chunks >= cutlass.Int32(2):
                        start_lc = cutlass.Int32(1) if cutlass.const_expr(peel_first) else cutlass.Int32(0)
                        end_lc = seq_chunks - cutlass.Int32(1) if cutlass.const_expr(peel_last) else seq_chunks
                        if cutlass.const_expr(peel_first):
                            self._run_wy_chunk(
                                in_pipe,
                                in_cons,
                                out_pipe,
                                out_prod,
                                s_w,
                                s_q,
                                s_k_ds,
                                s_aqk,
                                s_gf,
                                s_u0_wg_vt,
                                s_out_wg_vt,
                                state_mma,
                                tok64_mma,
                                state_thr,
                                tok64_thr,
                                u0_s2r_copy,
                                u0_copy_thr,
                                out_r2s_copy,
                                out_copy_thr,
                                token_coords,
                                state_acc,
                                out_acc,
                                out_src,
                                scale,
                                cutlass.Int32(CHUNK_SIZE),
                                True,
                                True,
                            )
                            out_prod.advance()
                            in_pipe.consumer_release(in_cons)
                            in_cons.advance()
                        for lc in cutlass.range(start_lc, end_lc, unroll=1):
                            valid_t = cutlass.Int32(CHUNK_SIZE)
                            if cutlass.const_expr(not peel_last):
                                if lc + cutlass.Int32(1) == seq_chunks:
                                    valid_t = last_valid
                            self._run_wy_chunk(
                                in_pipe,
                                in_cons,
                                out_pipe,
                                out_prod,
                                s_w,
                                s_q,
                                s_k_ds,
                                s_aqk,
                                s_gf,
                                s_u0_wg_vt,
                                s_out_wg_vt,
                                state_mma,
                                tok64_mma,
                                state_thr,
                                tok64_thr,
                                u0_s2r_copy,
                                u0_copy_thr,
                                out_r2s_copy,
                                out_copy_thr,
                                token_coords,
                                state_acc,
                                out_acc,
                                out_src,
                                scale,
                                valid_t,
                                False,
                                True,
                            )
                            out_prod.advance()
                            in_pipe.consumer_release(in_cons)
                            in_cons.advance()
                        if cutlass.const_expr(peel_last):
                            self._run_wy_chunk(
                                in_pipe,
                                in_cons,
                                out_pipe,
                                out_prod,
                                s_w,
                                s_q,
                                s_k_ds,
                                s_aqk,
                                s_gf,
                                s_u0_wg_vt,
                                s_out_wg_vt,
                                state_mma,
                                tok64_mma,
                                state_thr,
                                tok64_thr,
                                u0_s2r_copy,
                                u0_copy_thr,
                                out_r2s_copy,
                                out_copy_thr,
                                token_coords,
                                state_acc,
                                out_acc,
                                out_src,
                                scale,
                                last_valid,
                                False,
                                False,
                            )
                            out_prod.advance()
                            in_pipe.consumer_release(in_cons)
                            in_cons.advance()
                    else:
                        zero_one = peel_first
                        need_one = not peel_last
                        self._run_wy_chunk(
                            in_pipe,
                            in_cons,
                            out_pipe,
                            out_prod,
                            s_w,
                            s_q,
                            s_k_ds,
                            s_aqk,
                            s_gf,
                            s_u0_wg_vt,
                            s_out_wg_vt,
                            state_mma,
                            tok64_mma,
                            state_thr,
                            tok64_thr,
                            u0_s2r_copy,
                            u0_copy_thr,
                            out_r2s_copy,
                            out_copy_thr,
                            token_coords,
                            state_acc,
                            out_acc,
                            out_src,
                            scale,
                            last_valid,
                            zero_one,
                            need_one,
                        )
                        out_prod.advance()
                        in_pipe.consumer_release(in_cons)
                        in_cons.advance()
                else:
                    for lc in cutlass.range(seq_chunks, unroll=1):
                        valid_t = cutlass.Int32(CHUNK_SIZE)
                        if lc + cutlass.Int32(1) == seq_chunks:
                            valid_t = last_valid
                        self._run_wy_chunk(
                            in_pipe,
                            in_cons,
                            out_pipe,
                            out_prod,
                            s_w,
                            s_q,
                            s_k_ds,
                            s_aqk,
                            s_gf,
                            s_u0_wg_vt,
                            s_out_wg_vt,
                            state_mma,
                            tok64_mma,
                            state_thr,
                            tok64_thr,
                            u0_s2r_copy,
                            u0_copy_thr,
                            out_r2s_copy,
                            out_copy_thr,
                            token_coords,
                            state_acc,
                            out_acc,
                            out_src,
                            scale,
                            valid_t,
                            False,
                            True,
                        )
                        out_prod.advance()
                        in_pipe.consumer_release(in_cons)
                        in_cons.advance()

                if cutlass.const_expr(self.store_final_state):
                    final_slot = seq
                    should_store = cutlass.Boolean(True)
                    if cutlass.const_expr(self.use_final_state_indices):
                        final_slot = cutlass.Int32(final_state_indices[seq])
                        should_store = final_slot >= cutlass.Int32(0)
                    if should_store:
                        _store_state_cs_f32x2(state_acc, state_coords, final_state, final_slot, v_head, state_v_start)

    @cute.jit
    def _staggered_io_loop(
        self,
        q_atom: cute.CopyAtom,
        q_tma: cute.Tensor,
        k_atom: cute.CopyAtom,
        k_tma: cute.Tensor,
        w_atom: cute.CopyAtom,
        w_tma: cute.Tensor,
        u0_atom: cute.CopyAtom,
        u0_tma: cute.Tensor,
        aqk_atom: cute.CopyAtom,
        aqk_tma: cute.Tensor,
        gf_atom: cute.CopyAtom,
        gf_tma: cute.Tensor,
        out_atom: cute.CopyAtom,
        out_tma: cute.Tensor,
        cu_seqlens: cute.Tensor,
        seq_chunk_offsets: cute.Tensor,
        output: cute.Tensor,
        num_sequences: cutlass.Int32,
        num_q_heads: cutlass.Int32,
        num_v_heads: cutlass.Int32,
        total_tokens: cutlass.Int32,
        total_chunks: cutlass.Int32,
        qk_layout: cute.ComposedLayout,
        tok_op_layout: cute.ComposedLayout,
        u0_layout: cute.ComposedLayout,
        out_layout: cute.ComposedLayout,
        gf_smem_layout: cute.Layout,
        storage,
        in_pipe,
        out_pipe,
        job_pipe,
        job_desc: cute.Tensor,
        counter: cute.Pointer,
    ) -> None:
        thread, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(thread // 32)
        lane_idx = thread % cutlass.Int32(32)
        block_x, _, _ = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()

        if warp_idx == cutlass.Int32(0):
            s_w = storage.w_buf.get_tensor(qk_layout.outer, swizzle=qk_layout.inner)
            s_k_sd = storage.k_buf.get_tensor(qk_layout.outer, swizzle=qk_layout.inner)
            s_q = storage.q_buf.get_tensor(qk_layout.outer, swizzle=qk_layout.inner)
            s_u0 = storage.u0_buf.get_tensor(u0_layout.outer, swizzle=u0_layout.inner)
            s_aqk = storage.aqk.get_tensor(tok_op_layout.outer, swizzle=tok_op_layout.inner)
            s_gf = storage.gf_buf.get_tensor(gf_smem_layout)

            w_smem, w_gmem = cpasync.tma_partition(
                w_atom,
                0,
                cute.make_layout(1),
                cute.group_modes(s_w, 0, 2),
                cute.group_modes(cute.local_tile(w_tma, (CHUNK_SIZE, HEAD_SIZE), (0, 0, None)), 0, 2),
            )
            if cutlass.const_expr(not self.single_state_owner):
                u0_smem, u0_gmem = cpasync.tma_partition(
                    u0_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(s_u0, 0, 2),
                    cute.group_modes(cute.local_tile(u0_tma, (CHUNK_SIZE, VALUE_SIZE), (0, 0, None)), 0, 2),
                )
            aqk_smem, aqk_gmem = cpasync.tma_partition(
                aqk_atom,
                0,
                cute.make_layout(1),
                cute.group_modes(s_aqk, 0, 2),
                cute.group_modes(cute.local_tile(aqk_tma, (CHUNK_SIZE, CHUNK_SIZE), (0, 0, None)), 0, 2),
            )
            gf_smem, gf_gmem = cpasync.tma_partition(
                gf_atom,
                0,
                cute.make_layout(1),
                cute.group_modes(s_gf, 0, 2),
                cute.group_modes(cute.local_tile(gf_tma, (2, CHUNK_SIZE), (0, 0, None)), 0, 2),
            )

            jobs = num_sequences * num_v_heads * cutlass.Int32(VALUE_SIZE // self.value_tile)
            common = total_chunks
            if cutlass.const_expr(not self.single_sequence):
                common = cutlass.Int32(seq_chunk_offsets[num_sequences + cutlass.Int32(1)])

            sliced = common >= cutlass.Int32(self.num_segments)
            prefix_waves = (jobs - cutlass.Int32(1)) // grid_x - cutlass.Int32(1)
            if prefix_waves < cutlass.Int32(0):
                prefix_waves = cutlass.Int32(0)
            prefix_jobs = prefix_waves * grid_x
            tail_jobs = jobs - prefix_jobs

            total_tasks = jobs
            if sliced:
                total_tasks = prefix_jobs + tail_jobs * cutlass.Int32(self.num_segments)

            group_size = num_v_heads // num_q_heads
            in_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.in_stages)
            job_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, _K2_JOB_STAGES)

            task = block_x
            while task < total_tasks:
                seq = cutlass.Int32(0)
                v_head = cutlass.Int32(0)
                tail_job = cutlass.Int32(0)
                seg_start = cutlass.Int32(0)
                seg_end = cutlass.Int32(0)
                part = cutlass.Int32(0)
                seg_chunks = cutlass.Int32(0)
                continues = cutlass.Int32(0)
                q_head = cutlass.Int32(0)
                chunk_base = cutlass.Int32(0)
                if lane_idx == cutlass.Int32(0):
                    job = cutlass.Int32(0)
                    is_tail_seg = cutlass.Int32(0)
                    if sliced and task >= prefix_jobs:
                        tail_task = task - prefix_jobs
                        part = tail_task // tail_jobs
                        tail_job = tail_task - part * tail_jobs
                        job = prefix_jobs + tail_job
                        is_tail_seg = cutlass.Int32(1)
                    else:
                        part = cutlass.Int32(0)
                        job = task
                        tail_job = task

                    if cutlass.const_expr(self.single_state_owner):
                        job_hv = job >> cutlass.Int32(1)
                    else:
                        job_hv = job

                    seq_start = cutlass.Int32(0)
                    seq_end = total_tokens
                    seq_chunk_base = cutlass.Int32(0)
                    seq_chunks = total_chunks
                    if cutlass.const_expr(self.single_sequence):
                        seq = cutlass.Int32(0)
                        v_head = job_hv
                    else:
                        logical_seq = job_hv // num_v_heads
                        v_head = job_hv - logical_seq * num_v_heads
                        seq = logical_seq
                        if cutlass.const_expr(self.length_ranked_sequence_order):
                            seq = _precomputed_lpt32_sequence(seq_chunk_offsets, logical_seq, num_sequences)
                        seq_start = cutlass.Int32(cu_seqlens[seq])
                        seq_end = cutlass.Int32(cu_seqlens[seq + cutlass.Int32(1)])
                        seq_chunk_base = cutlass.Int32(seq_chunk_offsets[seq])
                        seq_chunks = (seq_end - seq_start - cutlass.Int32(1)) // cutlass.Int32(CHUNK_SIZE) + cutlass.Int32(1)

                    q_head = v_head // group_size
                    if is_tail_seg != cutlass.Int32(0):
                        begin = (part * common) // cutlass.Int32(self.num_segments)
                        end = ((part + cutlass.Int32(1)) * common) // cutlass.Int32(self.num_segments)
                        if part + cutlass.Int32(1) < cutlass.Int32(self.num_segments):
                            continues = cutlass.Int32(1)
                            seg_end = seq_start + end * cutlass.Int32(CHUNK_SIZE)
                        else:
                            continues = cutlass.Int32(0)
                            seg_end = seq_end
                        seg_start = seq_start + begin * cutlass.Int32(CHUNK_SIZE)
                        seg_chunks = end - begin
                        chunk_base = seq_chunk_base + begin
                    else:
                        continues = cutlass.Int32(0)
                        seg_start = seq_start
                        seg_end = seq_end
                        seg_chunks = seq_chunks
                        chunk_base = seq_chunk_base

                seg_chunks = cute.arch.shuffle_sync(seg_chunks, 0)
                if seg_chunks > cutlass.Int32(0):
                    job_pipe.producer_acquire(job_prod)
                    slot = job_prod.index
                    if lane_idx == cutlass.Int32(0):
                        job_desc[slot, 0] = seq
                        job_desc[slot, 1] = v_head
                        job_desc[slot, 2] = tail_job
                        job_desc[slot, 3] = seg_start
                        job_desc[slot, 4] = seg_end
                        job_desc[slot, 5] = part
                        job_desc[slot, 6] = seg_chunks
                        job_desc[slot, 7] = continues
                    cute.arch.sync_warp()
                    v_head = job_desc[slot, 1]
                    seg_start = job_desc[slot, 3]
                    q_head = cute.arch.shuffle_sync(q_head, 0)
                    chunk_base = cute.arch.shuffle_sync(chunk_base, 0)
                    v_start = cutlass.Int32(0)
                    if cutlass.const_expr(self.single_state_owner):
                        v_start = (job_desc[slot, 2] & cutlass.Int32(1)) * cutlass.Int32(self.value_tile)
                    job_pipe.producer_commit(job_prod)
                    job_prod.advance()

                    if cutlass.const_expr(self.single_state_owner):
                        u0_base_view = cute.domain_offset((cutlass.Int32(0), v_start, cutlass.Int32(0)), u0_tma)

                    for step in cutlass.range(seg_chunks, unroll=1):
                        g_chunk = chunk_base + step
                        vh_idx = g_chunk * num_v_heads + v_head
                        c_start = seg_start + step * cutlass.Int32(CHUNK_SIZE)
                        k_view = cute.domain_offset((c_start, cutlass.Int32(0), cutlass.Int32(0)), k_tma)
                        k_tile = cute.zipped_divide(k_view[None, None, q_head], (CHUNK_SIZE, HEAD_SIZE))[
                            ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
                        ]
                        q_view = cute.domain_offset((c_start, cutlass.Int32(0), cutlass.Int32(0)), q_tma)
                        q_tile = cute.zipped_divide(q_view[None, None, q_head], (CHUNK_SIZE, HEAD_SIZE))[
                            ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
                        ]
                        st = in_prod.index
                        k_s, k_g_p = cpasync.tma_partition(
                            k_atom,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(s_k_sd[None, None, st], 0, 2),
                            cute.group_modes(k_tile, 0, 2),
                        )
                        q_s, q_g_p = cpasync.tma_partition(
                            q_atom,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(s_q[None, None, st], 0, 2),
                            cute.group_modes(q_tile, 0, 2),
                        )
                        in_pipe.producer_acquire(in_prod)
                        bar = in_pipe.producer_get_barrier(in_prod)
                        cute.copy(k_atom, k_g_p, k_s, tma_bar_ptr=bar)
                        cute.copy(w_atom, w_gmem[(None, vh_idx)], w_smem[(None, st)], tma_bar_ptr=bar)
                        cute.copy(gf_atom, gf_gmem[(None, vh_idx)], gf_smem[(None, st)], tma_bar_ptr=bar)
                        cute.copy(q_atom, q_g_p, q_s, tma_bar_ptr=bar)
                        if cutlass.const_expr(self.single_state_owner):
                            u0_tile = cute.zipped_divide(u0_base_view[None, None, vh_idx], (CHUNK_SIZE, self.value_tile))[
                                ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
                            ]
                            u0_s, u0_g_p = cpasync.tma_partition(
                                u0_atom,
                                0,
                                cute.make_layout(1),
                                cute.group_modes(s_u0[None, None, st], 0, 2),
                                cute.group_modes(u0_tile, 0, 2),
                            )
                            cute.copy(u0_atom, u0_g_p, u0_s, tma_bar_ptr=bar)
                        else:
                            cute.copy(u0_atom, u0_gmem[(None, vh_idx)], u0_smem[(None, st)], tma_bar_ptr=bar)
                        cute.copy(aqk_atom, aqk_gmem[(None, vh_idx)], aqk_smem[(None, st)], tma_bar_ptr=bar)
                        in_pipe.producer_commit(in_prod)
                        in_prod.advance()

                if cutlass.const_expr(self.single_sequence):
                    task = task + grid_x
                else:
                    if sliced:
                        task = task + grid_x
                    else:
                        if lane_idx == cutlass.Int32(0):
                            task = grid_x + _inc(counter)
                        task = cute.arch.shuffle_sync(task, 0)

            job_pipe.producer_acquire(job_prod)
            slot = job_prod.index
            if lane_idx == cutlass.Int32(0):
                job_desc[slot, 6] = cutlass.Int32(-1)
            cute.arch.sync_warp()
            job_pipe.producer_commit(job_prod)
            job_prod.advance()
            in_pipe.producer_tail(in_prod)
        else:
            s_out = storage.out_buf.get_tensor(out_layout.outer, swizzle=out_layout.inner)
            out_wait = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.out_stages)
            out_rel = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.out_stages)
            store_pipe = pipeline.PipelineTmaStore.create(
                num_stages=self.out_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            )
            tma_in_flight = cutlass.Int32(0)
            job_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, _K2_JOB_STAGES)
            running = cutlass.Boolean(True)
            while running:
                job_pipe.consumer_wait(job_cons)
                slot = job_cons.index
                seg_chunks = job_desc[slot, 6]
                running = seg_chunks > cutlass.Int32(0)
                v_head = cutlass.Int32(0)
                v_start = cutlass.Int32(0)
                seg_start = cutlass.Int32(0)
                seg_end = cutlass.Int32(0)
                if running:
                    v_head = job_desc[slot, 1]
                    if cutlass.const_expr(self.single_state_owner):
                        v_start = (job_desc[slot, 2] & cutlass.Int32(1)) * cutlass.Int32(self.value_tile)
                    seg_start = job_desc[slot, 3]
                    seg_end = job_desc[slot, 4]
                job_pipe.consumer_release(job_cons)
                job_cons.advance()

                if running:
                    for lc in cutlass.range(seg_chunks, unroll=1):
                        c_start = seg_start + lc * cutlass.Int32(CHUNK_SIZE)
                        valid_t = cutlass.Int32(CHUNK_SIZE)
                        if lc + cutlass.Int32(1) == seg_chunks:
                            valid_t = seg_end - c_start

                        out_pipe.consumer_wait(out_wait)
                        if valid_t == cutlass.Int32(CHUNK_SIZE):
                            o_view = cute.domain_offset((c_start, v_start, cutlass.Int32(0)), out_tma)
                            o_tile = cute.zipped_divide(o_view[None, None, v_head], (CHUNK_SIZE, self.value_tile))[
                                ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
                            ]
                            o_smem, o_gmem = cpasync.tma_partition(
                                out_atom,
                                0,
                                cute.make_layout(1),
                                cute.group_modes(s_out[None, None, out_wait.index], 0, 2),
                                cute.group_modes(o_tile, 0, 2),
                            )
                            cute.arch.fence_view_async_shared()
                            cute.copy(out_atom, o_smem, o_gmem)
                            store_pipe.producer_commit()
                            if tma_in_flight > cutlass.Int32(0):
                                store_pipe.producer_acquire()
                                cute.arch.sync_warp()
                                out_pipe.consumer_release(out_rel)
                                out_rel.advance()
                            else:
                                tma_in_flight = cutlass.Int32(1)
                        else:
                            if tma_in_flight > cutlass.Int32(0):
                                store_pipe.producer_tail()
                                cute.arch.sync_warp()
                                out_pipe.consumer_release(out_rel)
                                out_rel.advance()
                                tma_in_flight = cutlass.Int32(0)
                            _store_output_tail(
                                s_out,
                                output,
                                out_wait.index,
                                c_start,
                                valid_t,
                                v_head,
                                v_start,
                                lane_idx,
                                self.value_tile,
                            )
                            cute.arch.sync_warp()
                            out_pipe.consumer_release(out_rel)
                            out_rel.advance()
                        out_wait.advance()

            if tma_in_flight > cutlass.Int32(0):
                store_pipe.producer_tail()
                cute.arch.sync_warp()
                out_pipe.consumer_release(out_rel)
                out_rel.advance()

    @cute.jit
    def _staggered_state_loop(
        self,
        initial_state_indices: cute.Tensor,
        final_state_indices: cute.Tensor,
        initial_state: cute.Tensor,
        final_state: cute.Tensor,
        scale: cutlass.Float32,
        state_mma: cute.TiledMma,
        tok64_mma: cute.TiledMma,
        qk_layout: cute.ComposedLayout,
        tok_op_layout: cute.ComposedLayout,
        u0_layout: cute.ComposedLayout,
        out_layout: cute.ComposedLayout,
        gf_smem_layout: cute.Layout,
        cont_state: cute.Tensor,
        ready_ptr: cute.Pointer,
        storage,
        in_pipe,
        out_pipe,
        job_pipe,
        job_desc: cute.Tensor,
    ) -> None:
        thread, _, _ = cute.arch.thread_idx()
        wg = cute.arch.make_warp_uniform(thread // _WARP_GROUP_SIZE)
        tid = thread - wg * _WARP_GROUP_SIZE
        state_slab = wg - cutlass.Int32(1)
        shared_v_start = state_slab * cutlass.Int32(self.state_value_tile)

        s_w = storage.w_buf.get_tensor(qk_layout.outer, swizzle=qk_layout.inner)
        k_ds_layout = cute.select(qk_layout, [1, 0, 2])
        s_k_ds = storage.k_buf.get_tensor(k_ds_layout.outer, swizzle=k_ds_layout.inner)
        s_q = storage.q_buf.get_tensor(qk_layout.outer, swizzle=qk_layout.inner)
        u0_vt_layout = cute.select(u0_layout, [1, 0, 2])
        s_u0_vt = storage.u0_buf.get_tensor(u0_vt_layout.outer, swizzle=u0_vt_layout.inner)
        s_aqk = storage.aqk.get_tensor(tok_op_layout.outer, swizzle=tok_op_layout.inner)
        out_vt_layout = cute.select(out_layout, [1, 0, 2])
        s_out_vt = storage.out_buf.get_tensor(out_vt_layout.outer, swizzle=out_vt_layout.inner)
        s_gf = storage.gf_buf.get_tensor(gf_smem_layout)

        state_thr = state_mma.get_slice(tid)
        tok64_thr = tok64_mma.get_slice(tid)
        token_coords = tok64_thr.partition_C(cute.make_identity_tensor((self.state_value_tile, CHUNK_SIZE)))
        if cutlass.const_expr(self.has_initial_state or self.store_final_state):
            state_coords = state_thr.partition_C(cute.make_identity_tensor((self.state_value_tile, HEAD_SIZE)))
        state_acc = state_thr.make_fragment_C(state_thr.partition_shape_C((self.state_value_tile, HEAD_SIZE)))

        u0_s2r_atom = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4),
            cutlass.BFloat16,
        )
        u0_s2r_copy = cute.make_tiled_copy_C(u0_s2r_atom, tok64_mma)
        u0_copy_thr = u0_s2r_copy.get_slice(tid)
        s_u0_wg_vt = cute.local_tile(s_u0_vt, (self.state_value_tile, CHUNK_SIZE), (state_slab, 0, None))

        out_r2s_atom = cute.make_copy_atom(
            warp.StMatrix8x8x16bOp(transpose=True, num_matrices=4),
            cutlass.BFloat16,
        )
        out_r2s_copy = cute.make_tiled_copy_C(out_r2s_atom, tok64_mma)
        out_copy_thr = out_r2s_copy.get_slice(tid)
        s_out_wg_vt = cute.local_tile(s_out_vt, (self.state_value_tile, CHUNK_SIZE), (state_slab, 0, None))

        out_acc = tok64_thr.make_fragment_C(tok64_thr.partition_shape_C((self.state_value_tile, CHUNK_SIZE)))
        out_src = out_copy_thr.retile(out_acc)

        in_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.in_stages)
        if cutlass.const_expr(self.single_state_owner):
            in_rel = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.in_stages)
            in_next = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.in_stages)
            in_next.advance()
        out_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.out_stages)
        job_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, _K2_JOB_STAGES)
        running = cutlass.Boolean(True)
        while running:
            job_pipe.consumer_wait(job_cons)
            slot = job_cons.index
            seg_chunks = job_desc[slot, 6]
            running = seg_chunks > cutlass.Int32(0)
            seq = cutlass.Int32(0)
            v_head = cutlass.Int32(0)
            job = cutlass.Int32(0)
            seg_start = cutlass.Int32(0)
            seg_end = cutlass.Int32(0)
            part = cutlass.Int32(0)
            continues = cutlass.Int32(0)
            if running:
                seq = job_desc[slot, 0]
                v_head = job_desc[slot, 1]
                job = job_desc[slot, 2]
                seg_start = job_desc[slot, 3]
                seg_end = job_desc[slot, 4]
                part = job_desc[slot, 5]
                continues = job_desc[slot, 7]
            job_pipe.consumer_release(job_cons)
            job_cons.advance()

            if running:
                tail_job = job
                tail_slot = tail_job
                if cutlass.const_expr(self.single_state_owner):
                    tail_slot = tail_job >> cutlass.Int32(1)
                v_start = cutlass.Int32(0)
                if cutlass.const_expr(self.single_state_owner):
                    v_start = (tail_job & cutlass.Int32(1)) * cutlass.Int32(self.value_tile)
                state_v_start = v_start + shared_v_start
                last_valid = seg_end - (seg_start + (seg_chunks - cutlass.Int32(1)) * cutlass.Int32(CHUNK_SIZE))

                if part == cutlass.Int32(0):
                    if cutlass.const_expr(self.has_initial_state):
                        init_slot = seq
                        has_valid_init = cutlass.Boolean(True)
                        if cutlass.const_expr(self.use_initial_state_indices):
                            init_slot = cutlass.Int32(initial_state_indices[seq])
                            has_valid_init = init_slot >= cutlass.Int32(0)
                        if has_valid_init:
                            _load_state_cs_f32x2(state_acc, state_coords, initial_state, init_slot, v_head, state_v_start)
                        else:
                            state_acc.fill(0.0)
                    else:
                        state_acc.fill(0.0)
                else:
                    if wg == cutlass.Int32(1) and tid == cutlass.Int32(0):
                        while _acquire(ready_ptr + cutlass.Int32(4) + tail_job) < part:
                            _sleep64()
                    cute.arch.barrier(barrier_id=1, number_of_threads=self.threads_per_cta - _WARP_GROUP_SIZE)
                    _fence_acq_rel_gpu()
                    mat = cont_state[tail_slot, None, None]
                    self._checkpoint4(state_acc, mat, state_v_start, tid, False)

                peel_first = not self.single_state_owner and not self.has_initial_state
                peel_last = not self.single_state_owner and not self.store_final_state
                if cutlass.const_expr(peel_first or peel_last):
                    if seg_chunks >= cutlass.Int32(2):
                        mid_start = cutlass.Int32(0)
                        mid_end = seg_chunks
                        if cutlass.const_expr(peel_first):
                            if part == cutlass.Int32(0):
                                self._run_wy_chunk(
                                    in_pipe,
                                    in_cons,
                                    out_pipe,
                                    out_prod,
                                    s_w,
                                    s_q,
                                    s_k_ds,
                                    s_aqk,
                                    s_gf,
                                    s_u0_wg_vt,
                                    s_out_wg_vt,
                                    state_mma,
                                    tok64_mma,
                                    state_thr,
                                    tok64_thr,
                                    u0_s2r_copy,
                                    u0_copy_thr,
                                    out_r2s_copy,
                                    out_copy_thr,
                                    token_coords,
                                    state_acc,
                                    out_acc,
                                    out_src,
                                    scale,
                                    cutlass.Int32(CHUNK_SIZE),
                                    True,
                                    True,
                                )
                                out_prod.advance()
                                in_pipe.consumer_release(in_cons)
                                in_cons.advance()
                                mid_start = cutlass.Int32(1)
                        if cutlass.const_expr(peel_last):
                            if continues == cutlass.Int32(0):
                                mid_end = seg_chunks - cutlass.Int32(1)
                        for lc in cutlass.range(mid_start, mid_end, unroll=1):
                            valid_t = cutlass.Int32(CHUNK_SIZE)
                            if lc + cutlass.Int32(1) == seg_chunks:
                                valid_t = last_valid
                            self._run_wy_chunk(
                                in_pipe,
                                in_cons,
                                out_pipe,
                                out_prod,
                                s_w,
                                s_q,
                                s_k_ds,
                                s_aqk,
                                s_gf,
                                s_u0_wg_vt,
                                s_out_wg_vt,
                                state_mma,
                                tok64_mma,
                                state_thr,
                                tok64_thr,
                                u0_s2r_copy,
                                u0_copy_thr,
                                out_r2s_copy,
                                out_copy_thr,
                                token_coords,
                                state_acc,
                                out_acc,
                                out_src,
                                scale,
                                valid_t,
                                False,
                                True,
                            )
                            out_prod.advance()
                            in_pipe.consumer_release(in_cons)
                            in_cons.advance()
                        if cutlass.const_expr(peel_last):
                            if continues == cutlass.Int32(0):
                                self._run_wy_chunk(
                                    in_pipe,
                                    in_cons,
                                    out_pipe,
                                    out_prod,
                                    s_w,
                                    s_q,
                                    s_k_ds,
                                    s_aqk,
                                    s_gf,
                                    s_u0_wg_vt,
                                    s_out_wg_vt,
                                    state_mma,
                                    tok64_mma,
                                    state_thr,
                                    tok64_thr,
                                    u0_s2r_copy,
                                    u0_copy_thr,
                                    out_r2s_copy,
                                    out_copy_thr,
                                    token_coords,
                                    state_acc,
                                    out_acc,
                                    out_src,
                                    scale,
                                    last_valid,
                                    False,
                                    False,
                                )
                                out_prod.advance()
                                in_pipe.consumer_release(in_cons)
                                in_cons.advance()
                    else:
                        zero_one = part == cutlass.Int32(0) if cutlass.const_expr(peel_first) else False
                        need_one = continues != cutlass.Int32(0) if cutlass.const_expr(peel_last) else True
                        self._run_wy_chunk(
                            in_pipe,
                            in_cons,
                            out_pipe,
                            out_prod,
                            s_w,
                            s_q,
                            s_k_ds,
                            s_aqk,
                            s_gf,
                            s_u0_wg_vt,
                            s_out_wg_vt,
                            state_mma,
                            tok64_mma,
                            state_thr,
                            tok64_thr,
                            u0_s2r_copy,
                            u0_copy_thr,
                            out_r2s_copy,
                            out_copy_thr,
                            token_coords,
                            state_acc,
                            out_acc,
                            out_src,
                            scale,
                            last_valid,
                            zero_one,
                            need_one,
                        )
                        out_prod.advance()
                        in_pipe.consumer_release(in_cons)
                        in_cons.advance()
                elif cutlass.const_expr(self.single_state_owner):
                    if seg_chunks > cutlass.Int32(0):
                        in_pipe.consumer_wait(in_cons, in_pipe.consumer_try_wait(in_cons))
                    for lc in cutlass.range(seg_chunks, unroll=1):
                        valid_t = cutlass.Int32(CHUNK_SIZE)
                        if lc + cutlass.Int32(1) == seg_chunks:
                            valid_t = last_valid
                        self._run_wy_chunk(
                            in_pipe,
                            in_cons,
                            out_pipe,
                            out_prod,
                            s_w,
                            s_q,
                            s_k_ds,
                            s_aqk,
                            s_gf,
                            s_u0_wg_vt,
                            s_out_wg_vt,
                            state_mma,
                            tok64_mma,
                            state_thr,
                            tok64_thr,
                            u0_s2r_copy,
                            u0_copy_thr,
                            out_r2s_copy,
                            out_copy_thr,
                            token_coords,
                            state_acc,
                            out_acc,
                            out_src,
                            scale,
                            valid_t,
                            False,
                            True,
                            pre_waited=True,
                            in_rel=in_rel,
                            in_next=in_next,
                            has_prev=lc > cutlass.Int32(0),
                            has_next=lc + cutlass.Int32(1) < seg_chunks,
                        )
                        out_prod.advance()
                        if lc > cutlass.Int32(0):
                            in_rel.advance()
                        in_cons.advance()
                        in_next.advance()
                    if seg_chunks > cutlass.Int32(0):
                        in_pipe.consumer_release(in_rel)
                        in_rel.advance()
                else:
                    for lc in cutlass.range(seg_chunks, unroll=1):
                        valid_t = cutlass.Int32(CHUNK_SIZE)
                        if lc + cutlass.Int32(1) == seg_chunks:
                            valid_t = last_valid
                        self._run_wy_chunk(
                            in_pipe,
                            in_cons,
                            out_pipe,
                            out_prod,
                            s_w,
                            s_q,
                            s_k_ds,
                            s_aqk,
                            s_gf,
                            s_u0_wg_vt,
                            s_out_wg_vt,
                            state_mma,
                            tok64_mma,
                            state_thr,
                            tok64_thr,
                            u0_s2r_copy,
                            u0_copy_thr,
                            out_r2s_copy,
                            out_copy_thr,
                            token_coords,
                            state_acc,
                            out_acc,
                            out_src,
                            scale,
                            valid_t,
                            False,
                            True,
                        )
                        out_prod.advance()
                        in_pipe.consumer_release(in_cons)
                        in_cons.advance()

                if continues != cutlass.Int32(0):
                    mat = cont_state[tail_slot, None, None]
                    self._checkpoint4(state_acc, mat, state_v_start, tid, True)
                    _fence_acq_rel_gpu()
                    cute.arch.barrier(barrier_id=1, number_of_threads=self.threads_per_cta - _WARP_GROUP_SIZE)
                    if wg == cutlass.Int32(1) and tid == cutlass.Int32(0):
                        _release(ready_ptr + cutlass.Int32(4) + tail_job, part + cutlass.Int32(1))
                else:
                    if cutlass.const_expr(self.store_final_state):
                        final_slot = seq
                        should_store = cutlass.Boolean(True)
                        if cutlass.const_expr(self.use_final_state_indices):
                            final_slot = cutlass.Int32(final_state_indices[seq])
                            should_store = final_slot >= cutlass.Int32(0)
                        if should_store:
                            _store_state_cs_f32x2(state_acc, state_coords, final_state, final_slot, v_head, state_v_start)

    @cute.jit
    def _load_scan_m_mid_cta(
        self,
        m_mid: cute.Tensor,
        v_head: cutlass.Int32,
        q_m_ptr: cute.Pointer,
        w_m_ptr: cute.Pointer,
        k_m_ptr: cute.Pointer,
        global_warp_idx: cutlass.Int32,
        lane_idx: cutlass.Int32,
    ) -> None:
        # All 8 warps of the CTA async-copy m_mid[0, v_head] (128x128 FP32) into
        # stages 1..2 of q_buf (48 rows), w_buf (48 rows), and k_buf (32 rows)
        # with bank-conflict-free stride _SCAN_M_STRIDE = 136 (zero extra SMEM).
        m_copy = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
            cutlass.Float32,
            num_bits_per_copy=128,
        )
        lane_col = lane_idx * cutlass.Int32(4)

        for r_step in cutlass.range_constexpr(48 // 8):
            local_row = global_warp_idx + cutlass.Int32(r_step * 8)
            src_row = m_mid[cutlass.Int32(0), v_head, local_row, None]
            src = cute.make_tensor((src_row.iterator + lane_col).align(16), cute.make_layout(4))
            dst = cute.make_tensor(
                (q_m_ptr + local_row * cutlass.Int32(_SCAN_M_STRIDE) + lane_col).align(16),
                cute.make_layout(4),
            )
            cute.copy(m_copy, src, dst)

        for r_step in cutlass.range_constexpr(48 // 8):
            local_row = global_warp_idx + cutlass.Int32(r_step * 8)
            src_row = m_mid[cutlass.Int32(0), v_head, cutlass.Int32(48) + local_row, None]
            src = cute.make_tensor((src_row.iterator + lane_col).align(16), cute.make_layout(4))
            dst = cute.make_tensor(
                (w_m_ptr + local_row * cutlass.Int32(_SCAN_M_STRIDE) + lane_col).align(16),
                cute.make_layout(4),
            )
            cute.copy(m_copy, src, dst)

        for r_step in cutlass.range_constexpr(32 // 8):
            local_row = global_warp_idx + cutlass.Int32(r_step * 8)
            src_row = m_mid[cutlass.Int32(0), v_head, cutlass.Int32(96) + local_row, None]
            src = cute.make_tensor((src_row.iterator + lane_col).align(16), cute.make_layout(4))
            dst = cute.make_tensor(
                (k_m_ptr + local_row * cutlass.Int32(_SCAN_M_STRIDE) + lane_col).align(16),
                cute.make_layout(4),
            )
            cute.copy(m_copy, src, dst)

        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

    @cute.jit
    def _run_scan_tf32_strip(
        self,
        tf32_mma: cute.TiledMma,
        tf32_thr,
        tf32_acc: cute.Tensor,
        cont_state: cute.Tensor,
        v_head: cutlass.Int32,
        state_v_start: cutlass.Int32,
        s_m_ptr: cute.Pointer,
        k_base: cutlass.Constexpr[int],
        n_rows: cutlass.Constexpr[int],
    ) -> None:
        g_a_ptr = (cont_state[cutlass.Int32(0), v_head, state_v_start, None].iterator + cutlass.Int32(k_base)).align(16)
        g_a_strip = cute.make_tensor(
            g_a_ptr,
            cute.make_layout((self.state_value_tile, n_rows), stride=(HEAD_SIZE, 1)),
        )
        sB_strip = cute.make_tensor(
            s_m_ptr,
            cute.make_layout((HEAD_SIZE, n_rows), stride=(1, _SCAN_M_STRIDE)),
        )
        tCgA = tf32_thr.partition_A(g_a_strip)
        tCsB = tf32_thr.partition_B(sB_strip)
        g_a_1k = cute.local_tile(g_a_strip, (self.state_value_tile, 8), (0, 0))
        sB_1k = cute.local_tile(sB_strip, (HEAD_SIZE, 8), (0, 0))
        tCrA_0 = tf32_thr.make_fragment_A(tf32_thr.partition_A(g_a_1k))
        tCrA_1 = tf32_thr.make_fragment_A(tf32_thr.partition_A(g_a_1k))
        tCrB_0 = tf32_thr.make_fragment_B(tf32_thr.partition_B(sB_1k))
        tCrB_1 = tf32_thr.make_fragment_B(tf32_thr.partition_B(sB_1k))

        n_kb = n_rows // 8
        cute.recast_tensor(tCrA_0[None, None, 0], cutlass.Float32).store(tCgA[None, None, 0].load())
        cute.recast_tensor(tCrB_0[None, None, 0], cutlass.Float32).store(tCsB[None, None, 0].load())
        for kb in cutlass.range_constexpr(n_kb):
            if cutlass.const_expr(kb % 2 == 0):
                if cutlass.const_expr(kb + 1 < n_kb):
                    cute.recast_tensor(tCrA_1[None, None, 0], cutlass.Float32).store(tCgA[None, None, kb + 1].load())
                    cute.recast_tensor(tCrB_1[None, None, 0], cutlass.Float32).store(tCsB[None, None, kb + 1].load())
                cute.gemm(tf32_mma, tf32_acc, tCrA_0[None, None, 0], tCrB_0[None, None, 0], tf32_acc)
            else:
                if cutlass.const_expr(kb + 1 < n_kb):
                    cute.recast_tensor(tCrA_0[None, None, 0], cutlass.Float32).store(tCgA[None, None, kb + 1].load())
                    cute.recast_tensor(tCrB_0[None, None, 0], cutlass.Float32).store(tCsB[None, None, kb + 1].load())
                cute.gemm(tf32_mma, tf32_acc, tCrA_1[None, None, 0], tCrB_1[None, None, 0], tf32_acc)

    @cute.jit
    def _issue_chain_tma_step(
        self,
        step: cutlass.Int32,
        chunk_base: cutlass.Int32,
        seq_start: cutlass.Int32,
        num_v_heads: cutlass.Int32,
        v_head: cutlass.Int32,
        q_head: cutlass.Int32,
        k_atom: cute.CopyAtom,
        k_tma: cute.Tensor,
        w_atom: cute.CopyAtom,
        w_smem,
        w_gmem,
        gf_atom: cute.CopyAtom,
        gf_smem,
        gf_gmem,
        q_atom: cute.CopyAtom,
        q_tma: cute.Tensor,
        u0_atom: cute.CopyAtom,
        u0_base_view,
        aqk_atom: cute.CopyAtom,
        aqk_smem,
        aqk_gmem,
        s_k_sd: cute.Tensor,
        s_q,
        s_u0,
        in_pipe,
        in_prod,
    ) -> None:
        g_chunk = chunk_base + step
        vh_idx = g_chunk * num_v_heads + v_head
        c_start = seq_start + step * cutlass.Int32(CHUNK_SIZE)
        k_view = cute.domain_offset((c_start, cutlass.Int32(0), cutlass.Int32(0)), k_tma)
        k_tile = cute.zipped_divide(k_view[None, None, q_head], (CHUNK_SIZE, HEAD_SIZE))[
            ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
        ]
        st = in_prod.index
        k_s, k_g_p = cpasync.tma_partition(
            k_atom,
            0,
            cute.make_layout(1),
            cute.group_modes(s_k_sd[None, None, st], 0, 2),
            cute.group_modes(k_tile, 0, 2),
        )

        in_pipe.producer_acquire(in_prod)
        bar = in_pipe.producer_get_barrier(in_prod)
        cute.copy(k_atom, k_g_p, k_s, tma_bar_ptr=bar)
        cute.copy(w_atom, w_gmem[(None, vh_idx)], w_smem[(None, st)], tma_bar_ptr=bar)
        cute.copy(gf_atom, gf_gmem[(None, vh_idx)], gf_smem[(None, st)], tma_bar_ptr=bar)
        if cutlass.const_expr(not self.transition_only):
            q_view = cute.domain_offset((c_start, cutlass.Int32(0), cutlass.Int32(0)), q_tma)
            q_tile = cute.zipped_divide(q_view[None, None, q_head], (CHUNK_SIZE, HEAD_SIZE))[
                ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
            ]
            q_s, q_g_p = cpasync.tma_partition(
                q_atom,
                0,
                cute.make_layout(1),
                cute.group_modes(s_q[None, None, st], 0, 2),
                cute.group_modes(q_tile, 0, 2),
            )
            u0_tile = cute.zipped_divide(u0_base_view[None, None, vh_idx], (CHUNK_SIZE, self.value_tile))[
                ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
            ]
            u0_s, u0_g_p = cpasync.tma_partition(
                u0_atom,
                0,
                cute.make_layout(1),
                cute.group_modes(s_u0[None, None, st], 0, 2),
                cute.group_modes(u0_tile, 0, 2),
            )
            cute.copy(q_atom, q_g_p, q_s, tma_bar_ptr=bar)
            cute.copy(u0_atom, u0_g_p, u0_s, tma_bar_ptr=bar)
            cute.copy(aqk_atom, aqk_gmem[(None, vh_idx)], aqk_smem[(None, st)], tma_bar_ptr=bar)
        in_pipe.producer_commit(in_prod)

    @cute.jit
    def _run_chain(
        self,
        q_atom: cute.CopyAtom,
        q_tma: cute.Tensor,
        k_atom: cute.CopyAtom,
        k_tma: cute.Tensor,
        w_atom: cute.CopyAtom,
        w_tma: cute.Tensor,
        u0_atom: cute.CopyAtom,
        u0_tma: cute.Tensor,
        aqk_atom: cute.CopyAtom,
        aqk_tma: cute.Tensor,
        gf_atom: cute.CopyAtom,
        gf_tma: cute.Tensor,
        out_atom: cute.CopyAtom,
        out_tma: cute.Tensor,
        cu_seqlens: cute.Tensor,
        seq_chunk_offsets: cute.Tensor,
        initial_state_indices: cute.Tensor,
        final_state_indices: cute.Tensor,
        initial_state: cute.Tensor,
        output: cute.Tensor,
        final_state: cute.Tensor,
        num_sequences: cutlass.Int32,
        num_q_heads: cutlass.Int32,
        num_v_heads: cutlass.Int32,
        total_tokens: cutlass.Int32,
        scale: cutlass.Float32,
        state_mma: cute.TiledMma,
        tok64_mma: cute.TiledMma,
        qk_layout: cute.ComposedLayout,
        tok_op_layout: cute.ComposedLayout,
        u0_layout: cute.ComposedLayout,
        out_layout: cute.ComposedLayout,
        gf_smem_layout: cute.Layout,
        storage,
        in_pipe,
        out_pipe,
        is_io: cutlass.Boolean,
        cont_state: cute.Tensor,
        control: cute.Tensor,
    ) -> None:
        thread, _, _ = cute.arch.thread_idx()
        work_index, _, _ = cute.arch.block_idx()
        wg = cute.arch.make_warp_uniform(thread // _WARP_GROUP_SIZE)
        tid = thread - wg * _WARP_GROUP_SIZE
        warp_idx = cute.arch.make_warp_uniform(tid // 32)
        lane_idx = tid % cutlass.Int32(32)

        value_tiles = cutlass.Int32(VALUE_SIZE // self.value_tile)
        per_seq_work = num_v_heads * value_tiles
        raw_seq = work_index // per_seq_work
        rem = work_index - raw_seq * per_seq_work
        v_head = rem // value_tiles
        v_tile_idx = rem - v_head * value_tiles
        v_start = v_tile_idx * cutlass.Int32(self.value_tile)
        group_size = num_v_heads // num_q_heads
        q_head = v_head // group_size

        seq = raw_seq
        seq_start = cutlass.Int32(0)
        seq_end = total_tokens
        chunk_base = cutlass.Int32(0)
        if cutlass.const_expr(not self.single_sequence):
            if cutlass.const_expr(self.length_ranked_sequence_order):
                seq = _precomputed_lpt32_sequence(seq_chunk_offsets, raw_seq, num_sequences)
            seq_start = cutlass.Int32(cu_seqlens[seq])
            seq_end = cutlass.Int32(cu_seqlens[seq + cutlass.Int32(1)])
            chunk_base = cutlass.Int32(seq_chunk_offsets[seq])
        seq_len = seq_end - seq_start
        seq_chunks = (seq_len - cutlass.Int32(1)) // cutlass.Int32(CHUNK_SIZE) + cutlass.Int32(1)

        s_w = storage.w_buf.get_tensor(qk_layout.outer, swizzle=qk_layout.inner)
        k_ds_layout = cute.select(qk_layout, [1, 0, 2])
        s_k_sd = storage.k_buf.get_tensor(qk_layout.outer, swizzle=qk_layout.inner)
        s_k_ds = storage.k_buf.get_tensor(k_ds_layout.outer, swizzle=k_ds_layout.inner)
        if cutlass.const_expr(self.inline_cp_scan):
            scan_m_off = CHUNK_SIZE * HEAD_SIZE // 2
            q_m_ptr = cute.recast_ptr(storage.q_buf.data_ptr(), dtype=cutlass.Float32) + scan_m_off
            w_m_ptr = cute.recast_ptr(storage.w_buf.data_ptr(), dtype=cutlass.Float32) + scan_m_off
            k_m_ptr = cute.recast_ptr(storage.k_buf.data_ptr(), dtype=cutlass.Float32) + scan_m_off
        s_q = None
        s_u0 = None
        s_u0_vt = None
        s_aqk = None
        s_out = None
        s_out_vt = None
        if cutlass.const_expr(not self.transition_only):
            s_q = storage.q_buf.get_tensor(qk_layout.outer, swizzle=qk_layout.inner)
            u0_vt_layout = cute.select(u0_layout, [1, 0, 2])
            s_u0 = storage.u0_buf.get_tensor(u0_layout.outer, swizzle=u0_layout.inner)
            s_u0_vt = storage.u0_buf.get_tensor(u0_vt_layout.outer, swizzle=u0_vt_layout.inner)
            s_aqk = storage.aqk.get_tensor(tok_op_layout.outer, swizzle=tok_op_layout.inner)
            out_vt_layout = cute.select(out_layout, [1, 0, 2])
            s_out = storage.out_buf.get_tensor(out_layout.outer, swizzle=out_layout.inner)
            s_out_vt = storage.out_buf.get_tensor(out_vt_layout.outer, swizzle=out_vt_layout.inner)
        s_gf = storage.gf_buf.get_tensor(gf_smem_layout)

        if cutlass.const_expr(self.inline_cp_scan):
            if seq == cutlass.Int32(2):
                self._load_scan_m_mid_cta(
                    control,
                    v_head,
                    q_m_ptr,
                    w_m_ptr,
                    k_m_ptr,
                    cute.arch.make_warp_uniform(thread // 32),
                    lane_idx,
                )

        if is_io:
            cute.arch.setmaxregister_decrease(_K2_PRODUCER_REGS_V64 if self.single_state_owner else _K2_PRODUCER_REGS_V128)
            if warp_idx == cutlass.Int32(0):
                in_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.in_stages)
                w_smem, w_gmem = cpasync.tma_partition(
                    w_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(s_w, 0, 2),
                    cute.group_modes(cute.local_tile(w_tma, (CHUNK_SIZE, HEAD_SIZE), (0, 0, None)), 0, 2),
                )
                gf_smem, gf_gmem = cpasync.tma_partition(
                    gf_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(s_gf, 0, 2),
                    cute.group_modes(cute.local_tile(gf_tma, (2, CHUNK_SIZE), (0, 0, None)), 0, 2),
                )
                aqk_smem = None
                aqk_gmem = None
                u0_base_view = None
                if cutlass.const_expr(not self.transition_only):
                    aqk_smem, aqk_gmem = cpasync.tma_partition(
                        aqk_atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(s_aqk, 0, 2),
                        cute.group_modes(cute.local_tile(aqk_tma, (CHUNK_SIZE, CHUNK_SIZE), (0, 0, None)), 0, 2),
                    )
                    u0_base_view = cute.domain_offset((cutlass.Int32(0), v_start, cutlass.Int32(0)), u0_tma)

                for step in cutlass.range(seq_chunks, unroll=1):
                    if cutlass.const_expr(self.inline_cp_scan):
                        if seq == cutlass.Int32(2) and step == cutlass.Int32(1):
                            cute.arch.mbarrier_wait(storage.scan_mbar.data_ptr(), cutlass.Int32(0))
                    self._issue_chain_tma_step(
                        step,
                        chunk_base,
                        seq_start,
                        num_v_heads,
                        v_head,
                        q_head,
                        k_atom,
                        k_tma,
                        w_atom,
                        w_smem,
                        w_gmem,
                        gf_atom,
                        gf_smem,
                        gf_gmem,
                        q_atom,
                        q_tma,
                        u0_atom,
                        u0_base_view,
                        aqk_atom,
                        aqk_smem,
                        aqk_gmem,
                        s_k_sd,
                        s_q,
                        s_u0,
                        in_pipe,
                        in_prod,
                    )
                    in_prod.advance()

            elif warp_idx == cutlass.Int32(1):
                if cutlass.const_expr(not self.transition_only):
                    out_wait = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.out_stages)
                    out_rel = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.out_stages)
                    store_pipe = pipeline.PipelineTmaStore.create(
                        num_stages=self.out_stages,
                        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                    )

                    for lc in cutlass.range(seq_chunks, unroll=1):
                        c_start = seq_start + lc * cutlass.Int32(CHUNK_SIZE)
                        valid_t = cutlass.Int32(CHUNK_SIZE)
                        if lc + cutlass.Int32(1) == seq_chunks:
                            valid_t = seq_end - c_start

                        out_pipe.consumer_wait(out_wait)
                        if valid_t == cutlass.Int32(CHUNK_SIZE):
                            o_view = cute.domain_offset((c_start, v_start, cutlass.Int32(0)), out_tma)
                            o_tile = cute.zipped_divide(o_view[None, None, v_head], (CHUNK_SIZE, self.value_tile))[
                                ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
                            ]
                            o_stage = s_out[None, None, out_wait.index]
                            o_smem, o_gmem = cpasync.tma_partition(
                                out_atom,
                                0,
                                cute.make_layout(1),
                                cute.group_modes(o_stage, 0, 2),
                                cute.group_modes(o_tile, 0, 2),
                            )
                            cute.arch.fence_view_async_shared()
                            cute.copy(out_atom, o_smem, o_gmem)
                            store_pipe.producer_commit()
                            if lc > cutlass.Int32(0):
                                store_pipe.producer_acquire()
                            cute.arch.sync_warp()
                            if lc > cutlass.Int32(0):
                                out_pipe.consumer_release(out_rel)
                                out_rel.advance()
                            if lc + cutlass.Int32(1) == seq_chunks:
                                store_pipe.producer_tail()
                                cute.arch.sync_warp()
                                out_pipe.consumer_release(out_rel)
                                out_rel.advance()
                        else:
                            store_pipe.producer_tail()
                            cute.arch.sync_warp()
                            if lc > cutlass.Int32(0):
                                out_pipe.consumer_release(out_rel)
                                out_rel.advance()
                            _store_output_tail(
                                s_out, output, out_wait.index, c_start, valid_t, v_head, v_start, lane_idx, self.value_tile
                            )
                            cute.arch.sync_warp()
                            out_pipe.consumer_release(out_rel)
                            out_rel.advance()
                        out_wait.advance()

        else:
            cute.arch.setmaxregister_increase(_K2_STATE_REGS_V64 if self.single_state_owner else _K2_STATE_REGS_V128)
            state_slab = wg - cutlass.Int32(1)
            shared_v_start = state_slab * cutlass.Int32(self.state_value_tile)
            state_v_start = v_start + shared_v_start

            state_thr = state_mma.get_slice(tid)
            tok64_thr = tok64_mma.get_slice(tid)
            token_coords = tok64_thr.partition_C(cute.make_identity_tensor((self.state_value_tile, CHUNK_SIZE)))
            if cutlass.const_expr(self.has_initial_state or self.store_final_state or self.inline_cp_scan):
                state_coords = state_thr.partition_C(cute.make_identity_tensor((self.state_value_tile, HEAD_SIZE)))
            state_acc = state_thr.make_fragment_C(state_thr.partition_shape_C((self.state_value_tile, HEAD_SIZE)))

            if cutlass.const_expr(not self.transition_only):
                u0_s2r_atom = cute.make_copy_atom(
                    warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4),
                    cutlass.BFloat16,
                )
                u0_s2r_copy = cute.make_tiled_copy_C(u0_s2r_atom, tok64_mma)
                u0_copy_thr = u0_s2r_copy.get_slice(tid)
                s_u0_wg_vt = cute.local_tile(s_u0_vt, (self.state_value_tile, CHUNK_SIZE), (state_slab, 0, None))

                out_r2s_atom = cute.make_copy_atom(
                    warp.StMatrix8x8x16bOp(transpose=True, num_matrices=4),
                    cutlass.BFloat16,
                )
                out_r2s_copy = cute.make_tiled_copy_C(out_r2s_atom, tok64_mma)
                out_copy_thr = out_r2s_copy.get_slice(tid)
                s_out_wg_vt = cute.local_tile(s_out_vt, (self.state_value_tile, CHUNK_SIZE), (state_slab, 0, None))

            if cutlass.const_expr(self.inline_cp_scan):
                if seq == cutlass.Int32(0):
                    if cutlass.const_expr(self.has_initial_state):
                        init_slot = seq
                        has_valid_init = cutlass.Boolean(True)
                        if cutlass.const_expr(self.use_initial_state_indices):
                            init_slot = cutlass.Int32(initial_state_indices[seq])
                            has_valid_init = init_slot >= cutlass.Int32(0)
                        if has_valid_init:
                            _load_state_cs_f32x2(state_acc, state_coords, initial_state, init_slot, v_head, state_v_start)
                        else:
                            state_acc.fill(0.0)
                    else:
                        state_acc.fill(0.0)
                elif seq == cutlass.Int32(1):
                    _load_state_cs_f32x2(state_acc, state_coords, cont_state, cutlass.Int32(0), v_head, state_v_start)
                else:
                    # Bank-conflict-free TF32 MMA inline CP scan for P=3 (seq == 2):
                    # state_acc = states_p1[1] + states_p1[0] @ m_mid[0]
                    _load_state_cs_f32x2(state_acc, state_coords, cont_state, cutlass.Int32(1), v_head, state_v_start)
                    tf32_mma = cute.make_tiled_mma(
                        warp.MmaTF32Op((16, 8, 8)),
                        atom_layout_mnk=(4, 1, 1),
                    )
                    tf32_thr = tf32_mma.get_slice(tid)
                    tf32_acc = cute.make_tensor(
                        state_acc.iterator,
                        cute.make_layout(tf32_thr.partition_shape_C((self.state_value_tile, HEAD_SIZE))),
                    )
                    self._run_scan_tf32_strip(tf32_mma, tf32_thr, tf32_acc, cont_state, v_head, state_v_start, q_m_ptr, 0, 48)
                    self._run_scan_tf32_strip(tf32_mma, tf32_thr, tf32_acc, cont_state, v_head, state_v_start, w_m_ptr, 48, 48)
                    self._run_scan_tf32_strip(tf32_mma, tf32_thr, tf32_acc, cont_state, v_head, state_v_start, k_m_ptr, 96, 32)
                    cute.arch.mbarrier_arrive(storage.scan_mbar.data_ptr())
            elif cutlass.const_expr(self.has_initial_state):
                init_slot = seq
                has_valid_init = cutlass.Boolean(True)
                if cutlass.const_expr(self.use_initial_state_indices):
                    init_slot = cutlass.Int32(initial_state_indices[seq])
                    has_valid_init = init_slot >= cutlass.Int32(0)
                if has_valid_init:
                    _load_state_cs_f32x2(state_acc, state_coords, initial_state, init_slot, v_head, state_v_start)
                else:
                    state_acc.fill(0.0)
            else:
                state_acc.fill(0.0)

            in_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.in_stages)
            out_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.out_stages)
            if cutlass.const_expr(not self.transition_only):
                out_acc = tok64_thr.make_fragment_C(tok64_thr.partition_shape_C((self.state_value_tile, CHUNK_SIZE)))
                out_src = out_copy_thr.retile(out_acc)

            if cutlass.const_expr(self.transition_only):
                in_rel = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.in_stages)
                in_next = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.in_stages)
                in_next.advance()
                if seq_chunks > cutlass.Int32(0):
                    in_pipe.consumer_wait(in_cons, in_pipe.consumer_try_wait(in_cons))
                for lc in cutlass.range(seq_chunks, unroll=1):
                    c_start = seq_start + lc * cutlass.Int32(CHUNK_SIZE)
                    valid_t = cutlass.Int32(CHUNK_SIZE)
                    if lc + cutlass.Int32(1) == seq_chunks:
                        valid_t = seq_end - c_start

                    st = in_cons.index
                    w_b = tok64_thr.make_fragment_B(tok64_thr.partition_B(s_w[None, None, st]))
                    tr_state_a = _make_acc_into_op(state_acc, tok64_mma)
                    _fence_register_fragment(tr_state_a)

                    # CP Pass 1B fast path: only SW = S @ W^T and S = exp(G_{L-1})*S - (SW * tail_decay) @ K.
                    sw_acc = tok64_thr.make_fragment_C(tok64_thr.partition_shape_C((self.state_value_tile, CHUNK_SIZE)))
                    warpgroup.fence()
                    _wgmma_gemm(tok64_mma, sw_acc, tr_state_a, w_b, False)
                    warpgroup.commit_group()
                    if lc > cutlass.Int32(0):
                        in_pipe.consumer_release(in_rel)

                    k_ds_op = state_thr.make_fragment_B(state_thr.partition_B(s_k_ds[None, None, st]))

                    neg_tail = cute.make_rmem_tensor((16,), cutlass.Float32)
                    for pair in cutlass.range_constexpr(8):
                        _, p_ti0 = token_coords[4 * pair]
                        td0, td1 = _load_gf_pair(s_gf, 1, p_ti0, st)
                        neg_tail[2 * pair] = -td0
                        neg_tail[2 * pair + 1] = -td1

                    chunk_decay = s_gf[cutlass.Int32(0), valid_t - cutlass.Int32(1), st]
                    if cutlass.const_expr(self.fold_scale):
                        chunk_decay = chunk_decay * scale
                    for dec_i in cutlass.range(cute.size(state_acc), unroll_full=True):
                        state_acc[dec_i] = state_acc[dec_i] * chunk_decay
                    _fence_register_fragment(state_acc)

                    warpgroup.wait_group(0)

                    if valid_t == cutlass.Int32(CHUNK_SIZE):
                        for base in cutlass.range_constexpr(0, cute.size(sw_acc), 4):
                            nt0 = neg_tail[base // 2]
                            nt1 = neg_tail[base // 2 + 1]
                            sw_acc[base] = sw_acc[base] * nt0
                            sw_acc[base + 1] = sw_acc[base + 1] * nt1
                            sw_acc[base + 2] = sw_acc[base + 2] * nt0
                            sw_acc[base + 3] = sw_acc[base + 3] * nt1
                    else:
                        for base in cutlass.range_constexpr(0, cute.size(sw_acc), 4):
                            _, ti0 = token_coords[base]
                            _, ti1 = token_coords[base + 1]
                            if ti0 < valid_t:
                                nt0 = neg_tail[base // 2]
                                sw_acc[base] = sw_acc[base] * nt0
                                sw_acc[base + 2] = sw_acc[base + 2] * nt0
                            else:
                                sw_acc[base] = cutlass.Float32(0.0)
                                sw_acc[base + 2] = cutlass.Float32(0.0)
                            if ti1 < valid_t:
                                nt1 = neg_tail[base // 2 + 1]
                                sw_acc[base + 1] = sw_acc[base + 1] * nt1
                                sw_acc[base + 3] = sw_acc[base + 3] * nt1
                            else:
                                sw_acc[base + 1] = cutlass.Float32(0.0)
                                sw_acc[base + 3] = cutlass.Float32(0.0)
                    val_dec_a = _make_acc_into_op(sw_acc, state_mma)
                    _fence_register_fragment(val_dec_a)
                    warpgroup.fence()
                    _wgmma_gemm(state_mma, state_acc, val_dec_a, k_ds_op, True)
                    warpgroup.commit_group()
                    if lc + cutlass.Int32(1) < seq_chunks:
                        in_pipe.consumer_wait(in_next, in_pipe.consumer_try_wait(in_next))
                    warpgroup.wait_group(0)

                    if lc > cutlass.Int32(0):
                        in_rel.advance()
                    in_cons.advance()
                    in_next.advance()
                if seq_chunks > cutlass.Int32(0):
                    in_pipe.consumer_release(in_rel)
                    in_rel.advance()
            else:
                last_valid = seq_end - (seq_start + (seq_chunks - cutlass.Int32(1)) * cutlass.Int32(CHUNK_SIZE))
                peel_first_always = not self.single_state_owner and not self.has_initial_state and not self.inline_cp_scan
                peel_first_inline0 = False
                peel_last = not self.single_state_owner and not self.store_final_state
                if cutlass.const_expr(peel_first_always or peel_first_inline0 or peel_last):
                    if seq_chunks >= cutlass.Int32(2):
                        start_lc = cutlass.Int32(0)
                        end_lc = seq_chunks - cutlass.Int32(1) if cutlass.const_expr(peel_last) else seq_chunks
                        if cutlass.const_expr(peel_first_always):
                            self._run_wy_chunk(
                                in_pipe,
                                in_cons,
                                out_pipe,
                                out_prod,
                                s_w,
                                s_q,
                                s_k_ds,
                                s_aqk,
                                s_gf,
                                s_u0_wg_vt,
                                s_out_wg_vt,
                                state_mma,
                                tok64_mma,
                                state_thr,
                                tok64_thr,
                                u0_s2r_copy,
                                u0_copy_thr,
                                out_r2s_copy,
                                out_copy_thr,
                                token_coords,
                                state_acc,
                                out_acc,
                                out_src,
                                scale,
                                cutlass.Int32(CHUNK_SIZE),
                                True,
                                True,
                            )
                            out_prod.advance()
                            in_pipe.consumer_release(in_cons)
                            in_cons.advance()
                            start_lc = cutlass.Int32(1)
                        elif cutlass.const_expr(peel_first_inline0):
                            if seq == cutlass.Int32(0):
                                self._run_wy_chunk(
                                    in_pipe,
                                    in_cons,
                                    out_pipe,
                                    out_prod,
                                    s_w,
                                    s_q,
                                    s_k_ds,
                                    s_aqk,
                                    s_gf,
                                    s_u0_wg_vt,
                                    s_out_wg_vt,
                                    state_mma,
                                    tok64_mma,
                                    state_thr,
                                    tok64_thr,
                                    u0_s2r_copy,
                                    u0_copy_thr,
                                    out_r2s_copy,
                                    out_copy_thr,
                                    token_coords,
                                    state_acc,
                                    out_acc,
                                    out_src,
                                    scale,
                                    cutlass.Int32(CHUNK_SIZE),
                                    True,
                                    True,
                                )
                                out_prod.advance()
                                in_pipe.consumer_release(in_cons)
                                in_cons.advance()
                                start_lc = cutlass.Int32(1)
                        for lc in cutlass.range(start_lc, end_lc, unroll=1):
                            valid_t = cutlass.Int32(CHUNK_SIZE)
                            if cutlass.const_expr(not peel_last):
                                if lc + cutlass.Int32(1) == seq_chunks:
                                    valid_t = last_valid
                            self._run_wy_chunk(
                                in_pipe,
                                in_cons,
                                out_pipe,
                                out_prod,
                                s_w,
                                s_q,
                                s_k_ds,
                                s_aqk,
                                s_gf,
                                s_u0_wg_vt,
                                s_out_wg_vt,
                                state_mma,
                                tok64_mma,
                                state_thr,
                                tok64_thr,
                                u0_s2r_copy,
                                u0_copy_thr,
                                out_r2s_copy,
                                out_copy_thr,
                                token_coords,
                                state_acc,
                                out_acc,
                                out_src,
                                scale,
                                valid_t,
                                False,
                                True,
                            )
                            out_prod.advance()
                            in_pipe.consumer_release(in_cons)
                            in_cons.advance()
                        if cutlass.const_expr(peel_last):
                            self._run_wy_chunk(
                                in_pipe,
                                in_cons,
                                out_pipe,
                                out_prod,
                                s_w,
                                s_q,
                                s_k_ds,
                                s_aqk,
                                s_gf,
                                s_u0_wg_vt,
                                s_out_wg_vt,
                                state_mma,
                                tok64_mma,
                                state_thr,
                                tok64_thr,
                                u0_s2r_copy,
                                u0_copy_thr,
                                out_r2s_copy,
                                out_copy_thr,
                                token_coords,
                                state_acc,
                                out_acc,
                                out_src,
                                scale,
                                last_valid,
                                False,
                                False,
                            )
                            out_prod.advance()
                            in_pipe.consumer_release(in_cons)
                            in_cons.advance()
                    else:
                        need_one = not peel_last
                        zero_one = seq == cutlass.Int32(0) if cutlass.const_expr(peel_first_inline0) else peel_first_always
                        self._run_wy_chunk(
                            in_pipe,
                            in_cons,
                            out_pipe,
                            out_prod,
                            s_w,
                            s_q,
                            s_k_ds,
                            s_aqk,
                            s_gf,
                            s_u0_wg_vt,
                            s_out_wg_vt,
                            state_mma,
                            tok64_mma,
                            state_thr,
                            tok64_thr,
                            u0_s2r_copy,
                            u0_copy_thr,
                            out_r2s_copy,
                            out_copy_thr,
                            token_coords,
                            state_acc,
                            out_acc,
                            out_src,
                            scale,
                            last_valid,
                            zero_one,
                            need_one,
                        )
                        out_prod.advance()
                        in_pipe.consumer_release(in_cons)
                        in_cons.advance()
                elif cutlass.const_expr(self.single_state_owner):
                    in_rel = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.in_stages)
                    in_next = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.in_stages)
                    in_next.advance()
                    if seq_chunks > cutlass.Int32(0):
                        in_pipe.consumer_wait(in_cons, in_pipe.consumer_try_wait(in_cons))
                    for lc in cutlass.range(seq_chunks, unroll=1):
                        valid_t = cutlass.Int32(CHUNK_SIZE)
                        if lc + cutlass.Int32(1) == seq_chunks:
                            valid_t = last_valid
                        self._run_wy_chunk(
                            in_pipe,
                            in_cons,
                            out_pipe,
                            out_prod,
                            s_w,
                            s_q,
                            s_k_ds,
                            s_aqk,
                            s_gf,
                            s_u0_wg_vt,
                            s_out_wg_vt,
                            state_mma,
                            tok64_mma,
                            state_thr,
                            tok64_thr,
                            u0_s2r_copy,
                            u0_copy_thr,
                            out_r2s_copy,
                            out_copy_thr,
                            token_coords,
                            state_acc,
                            out_acc,
                            out_src,
                            scale,
                            valid_t,
                            False,
                            True,
                            pre_waited=True,
                            in_rel=in_rel,
                            in_next=in_next,
                            has_prev=lc > cutlass.Int32(0),
                            has_next=lc + cutlass.Int32(1) < seq_chunks,
                        )
                        out_prod.advance()
                        if lc > cutlass.Int32(0):
                            in_rel.advance()
                        in_cons.advance()
                        in_next.advance()
                    if seq_chunks > cutlass.Int32(0):
                        in_pipe.consumer_release(in_rel)
                        in_rel.advance()
                else:
                    for lc in cutlass.range(seq_chunks, unroll=1):
                        valid_t = cutlass.Int32(CHUNK_SIZE)
                        if lc + cutlass.Int32(1) == seq_chunks:
                            valid_t = last_valid
                        self._run_wy_chunk(
                            in_pipe,
                            in_cons,
                            out_pipe,
                            out_prod,
                            s_w,
                            s_q,
                            s_k_ds,
                            s_aqk,
                            s_gf,
                            s_u0_wg_vt,
                            s_out_wg_vt,
                            state_mma,
                            tok64_mma,
                            state_thr,
                            tok64_thr,
                            u0_s2r_copy,
                            u0_copy_thr,
                            out_r2s_copy,
                            out_copy_thr,
                            token_coords,
                            state_acc,
                            out_acc,
                            out_src,
                            scale,
                            valid_t,
                            False,
                            True,
                        )
                        out_prod.advance()
                        in_pipe.consumer_release(in_cons)
                        in_cons.advance()

            if cutlass.const_expr(self.store_final_state):
                final_slot = seq
                should_store = cutlass.Boolean(True)
                if cutlass.const_expr(self.use_final_state_indices):
                    final_slot = cutlass.Int32(final_state_indices[seq])
                    should_store = final_slot >= cutlass.Int32(0)
                if should_store:
                    _store_state_cs_f32x2(state_acc, state_coords, final_state, final_slot, v_head, state_v_start)


_K3_Q_STAGES = 2
_K3_OUT_STAGES = 2
_K3_Q_TX_BYTES = CHUNK_SIZE * HEAD_SIZE * 2
_K3_HU_TX_BYTES = VALUE_SIZE * HEAD_SIZE * 2 + CHUNK_SIZE * VALUE_SIZE * 2 + CHUNK_SIZE * CHUNK_SIZE * 2 + 2 * CHUNK_SIZE * 4


class GDNStateKernel:
    """State-only Hopper SM90a WY recurrence kernel for chunk-parallel output split.

    Executes only TWO WGMMAs per chunk (``SW = S @ W^T`` and ``S += U_dec @ K``),
    eliminating ``O1``, ``O2``, ``Q``, and ``A_qk`` from the serial state loop.
    Publishes each chunk's pre-chunk BF16 state ``H`` to ``ws_h`` (overlapped with
    ``SW``) and updates ``ws_u0`` in-place with ``U = U_0 - SW`` via async TMA S2G
    stores (overlapped with ``S += U_dec @ K``) for consumption by ``GDNOutputKernel``.
    """

    def __init__(
        self,
        *,
        has_initial_state: bool = False,
        store_final_state: bool = False,
        value_tile: int = VALUE_SIZE,
        single_state_owner: bool = False,
        single_sequence: bool = False,
        length_ranked_sequence_order: bool = True,
        use_initial_state_indices: bool = False,
        use_final_state_indices: bool = False,
        strided_inputs: bool = False,
        save_chunk_outputs: bool = True,
        fold_scale: bool = False,
    ) -> None:
        if value_tile not in (64, VALUE_SIZE):
            raise ValueError(f"unsupported value_tile: {value_tile}")
        self.has_initial_state = has_initial_state
        self.store_final_state = store_final_state
        self.value_tile = value_tile
        self.single_state_owner = single_state_owner
        self.single_sequence = single_sequence
        self.state_value_tile = _STATE_VALUE_TILE
        self.length_ranked_sequence_order = length_ranked_sequence_order and not single_sequence
        self.use_initial_state_indices = use_initial_state_indices
        self.use_final_state_indices = use_final_state_indices
        self.strided_inputs = strided_inputs
        self.save_chunk_outputs = save_chunk_outputs
        self.fold_scale = fold_scale
        self.threads_per_cta = (2 if single_state_owner else 3) * _WARP_GROUP_SIZE
        if save_chunk_outputs:
            if single_state_owner:
                self.in_stages = _K2_STATE_IN_STAGES_V64
                self.out_stages = _K2_OUT_STAGES
            else:
                self.in_stages = _K2_STATE_IN_STAGES_V128
                self.out_stages = 1
        else:
            self.in_stages = _K2_STATE_IN_STAGES_NOOUT_V64 if single_state_owner else _K2_STATE_IN_STAGES_NOOUT_V128
            self.out_stages = _K2_OUT_STAGES

    @cute.jit
    def __call__(
        self,
        k: cute.Tensor,
        ws_w: cute.Tensor,
        ws_u0: cute.Tensor,
        ws_g_factors: cute.Tensor,
        ws_h: cute.Tensor,
        cu_seqlens: cute.Tensor,
        seq_chunk_offsets: cute.Tensor,
        initial_state_indices: cute.Tensor,
        final_state_indices: cute.Tensor,
        initial_state: cute.Tensor,
        final_state: cute.Tensor,
        num_sequences: cutlass.Int32,
        num_q_heads: cutlass.Int32,
        num_v_heads: cutlass.Int32,
        total_tokens: cutlass.Int32,
        total_chunks: cutlass.Int32,
        inv_scale: cutlass.Float32,
        stream: cuda.CUstream,
    ) -> None:
        state_op = warpgroup.MmaF16BF16Op(
            cutlass.BFloat16,
            cutlass.Float32,
            (self.state_value_tile, HEAD_SIZE, _WGMMA_K),
            warpgroup.OperandSource.RMEM,
            OperandMajorMode.K,
            OperandMajorMode.MN,
        )
        tok64_op = warpgroup.MmaF16BF16Op(
            cutlass.BFloat16,
            cutlass.Float32,
            (self.state_value_tile, CHUNK_SIZE, _WGMMA_K),
            warpgroup.OperandSource.RMEM,
            OperandMajorMode.K,
            OperandMajorMode.K,
        )
        state_mma = cute.make_tiled_mma(cute.make_mma_atom(state_op), cute.make_layout((1, 1, 1)))
        tok64_mma = cute.make_tiled_mma(cute.make_mma_atom(tok64_op), cute.make_layout((1, 1, 1)))

        op_atom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, cutlass.BFloat16)
        qk_layout = cute.tile_to_shape(op_atom, (CHUNK_SIZE, HEAD_SIZE, self.in_stages), (0, 1, 2))
        u0_layout = cute.tile_to_shape(op_atom, (CHUNK_SIZE, self.value_tile, self.in_stages), (0, 1, 2))
        h_out_layout = cute.tile_to_shape(op_atom, (self.value_tile, HEAD_SIZE, self.out_stages), (0, 1, 2))
        u_out_layout = cute.tile_to_shape(op_atom, (CHUNK_SIZE, self.value_tile, self.out_stages), (0, 1, 2))
        gf_smem_layout = cute.make_layout(
            (2, CHUNK_SIZE, self.in_stages),
            stride=(CHUNK_SIZE, 1, 2 * CHUNK_SIZE),
        )

        vh_chunks = total_chunks * num_v_heads
        ws_key_g_layout = cute.make_layout(
            (CHUNK_SIZE, HEAD_SIZE, vh_chunks),
            stride=(HEAD_SIZE, 1, CHUNK_SIZE * HEAD_SIZE),
        )
        ws_gf_g_layout = cute.make_layout(
            (2, CHUNK_SIZE, vh_chunks),
            stride=(CHUNK_SIZE, 1, 2 * CHUNK_SIZE),
        )
        w_g = cute.make_tensor(ws_w.iterator, ws_key_g_layout)
        u0_g = cute.make_tensor(ws_u0.iterator, ws_key_g_layout)
        gf_g = cute.make_tensor(ws_g_factors.iterator, ws_gf_g_layout)

        q_heads = cute.size(k, mode=[1])
        token_extent = cute.size(k, mode=[0])
        if cutlass.const_expr(self.strided_inputs):
            k_g = cute.make_tensor(
                k.iterator,
                cute.make_layout((token_extent, HEAD_SIZE, q_heads), stride=(k.stride[0], 1, k.stride[1])),
            )
        else:
            k_g = cute.make_tensor(
                k.iterator,
                cute.make_layout((token_extent, HEAD_SIZE, q_heads), stride=(q_heads * HEAD_SIZE, 1, HEAD_SIZE)),
            )

        k_atom, k_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), k_g, cute.slice_(qk_layout, (None, None, 0)), (CHUNK_SIZE, HEAD_SIZE)
        )
        w_atom, w_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), w_g, cute.slice_(qk_layout, (None, None, 0)), (CHUNK_SIZE, HEAD_SIZE)
        )
        u0_atom, u0_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), u0_g, cute.slice_(u0_layout, (None, None, 0)), (CHUNK_SIZE, self.value_tile)
        )
        gf_atom, gf_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), gf_g, cute.slice_(gf_smem_layout, (None, None, 0)), (2, CHUNK_SIZE)
        )
        if cutlass.const_expr(self.save_chunk_outputs):
            ws_h_g_layout = cute.make_layout(
                (VALUE_SIZE, HEAD_SIZE, vh_chunks),
                stride=(HEAD_SIZE, 1, VALUE_SIZE * HEAD_SIZE),
            )
            h_g = cute.make_tensor(ws_h.iterator, ws_h_g_layout)
            h_out_atom, h_out_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                h_g,
                cute.slice_(h_out_layout, (None, None, 0)),
                (self.value_tile, HEAD_SIZE),
            )
            u_out_atom, u_out_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                u0_g,
                cute.slice_(u_out_layout, (None, None, 0)),
                (CHUNK_SIZE, self.value_tile),
            )
        else:
            # CP only needs the terminal state. The ws_h argument is a placeholder.
            h_out_atom, h_out_tma = None, None
            u_out_atom, u_out_tma = None, None

        h_out_elems = cute.cosize(h_out_layout) if self.save_chunk_outputs else 1
        u_out_elems = cute.cosize(u_out_layout) if self.save_chunk_outputs else 1

        @cute.struct
        class SharedStorage:
            w_buf: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(qk_layout)], 1024]
            k_buf: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(qk_layout)], 1024]
            u0_buf: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(u0_layout)], 1024]
            h_out_buf: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, h_out_elems], 1024]
            u_out_buf: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, u_out_elems], 1024]
            gf_buf: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, cute.cosize(gf_smem_layout)], 128]
            in_barriers: cute.struct.MemRange[cutlass.Int64, 2 * self.in_stages]
            out_barriers: cute.struct.MemRange[cutlass.Int64, 2 * self.out_stages]

        self.shared_storage = SharedStorage
        self.kernel(
            k_atom,
            k_tma,
            w_atom,
            w_tma,
            u0_atom,
            u0_tma,
            gf_atom,
            gf_tma,
            h_out_atom,
            h_out_tma,
            u_out_atom,
            u_out_tma,
            cu_seqlens,
            seq_chunk_offsets,
            initial_state_indices,
            final_state_indices,
            initial_state,
            final_state,
            num_sequences,
            num_q_heads,
            num_v_heads,
            total_tokens,
            inv_scale,
            state_mma,
            tok64_mma,
            qk_layout,
            u0_layout,
            h_out_layout,
            u_out_layout,
            gf_smem_layout,
        ).launch(
            grid=(num_sequences * num_v_heads * cutlass.Int32(VALUE_SIZE // self.value_tile), 1, 1),
            block=(self.threads_per_cta, 1, 1),
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        k_atom: cute.CopyAtom,
        k_tma: cute.Tensor,
        w_atom: cute.CopyAtom,
        w_tma: cute.Tensor,
        u0_atom: cute.CopyAtom,
        u0_tma: cute.Tensor,
        gf_atom: cute.CopyAtom,
        gf_tma: cute.Tensor,
        h_out_atom: cute.CopyAtom | None,
        h_out_tma: cute.Tensor | None,
        u_out_atom: cute.CopyAtom | None,
        u_out_tma: cute.Tensor | None,
        cu_seqlens: cute.Tensor,
        seq_chunk_offsets: cute.Tensor,
        initial_state_indices: cute.Tensor,
        final_state_indices: cute.Tensor,
        initial_state: cute.Tensor,
        final_state: cute.Tensor,
        num_sequences: cutlass.Int32,
        num_q_heads: cutlass.Int32,
        num_v_heads: cutlass.Int32,
        total_tokens: cutlass.Int32,
        inv_scale: cutlass.Float32,
        state_mma: cute.TiledMma,
        tok64_mma: cute.TiledMma,
        qk_layout: cute.ComposedLayout,
        u0_layout: cute.ComposedLayout,
        h_out_layout: cute.ComposedLayout,
        u_out_layout: cute.ComposedLayout,
        gf_smem_layout: cute.Layout,
    ) -> None:
        thread, _, _ = cute.arch.thread_idx()
        work_index, _, _ = cute.arch.block_idx()
        wg = cute.arch.make_warp_uniform(thread // _WARP_GROUP_SIZE)
        tid = thread - wg * _WARP_GROUP_SIZE
        warp_idx = cute.arch.make_warp_uniform(tid // 32)

        value_tiles = cutlass.Int32(VALUE_SIZE // self.value_tile)
        per_seq_work = num_v_heads * value_tiles
        raw_seq = work_index // per_seq_work
        rem = work_index - raw_seq * per_seq_work
        v_head = rem // value_tiles
        v_tile_idx = rem - v_head * value_tiles
        v_start = v_tile_idx * cutlass.Int32(self.value_tile)
        group_size = num_v_heads // num_q_heads
        q_head = v_head // group_size

        seq = raw_seq
        seq_start = cutlass.Int32(0)
        seq_end = total_tokens
        chunk_base = cutlass.Int32(0)
        if cutlass.const_expr(not self.single_sequence):
            if cutlass.const_expr(self.length_ranked_sequence_order):
                seq = _precomputed_lpt32_sequence(seq_chunk_offsets, raw_seq, num_sequences)
            seq_start = cutlass.Int32(cu_seqlens[seq])
            seq_end = cutlass.Int32(cu_seqlens[seq + cutlass.Int32(1)])
            chunk_base = cutlass.Int32(seq_chunk_offsets[seq])
        seq_len = seq_end - seq_start
        seq_chunks = (seq_len + cutlass.Int32(CHUNK_SIZE - 1)) // cutlass.Int32(CHUNK_SIZE)

        allocator = _SMEM_ALLOCATOR()
        storage = allocator.allocate(self.shared_storage)
        s_w = storage.w_buf.get_tensor(qk_layout.outer, swizzle=qk_layout.inner)
        k_ds_layout = cute.select(qk_layout, [1, 0, 2])
        s_k_sd = storage.k_buf.get_tensor(qk_layout.outer, swizzle=qk_layout.inner)
        s_k_ds = storage.k_buf.get_tensor(k_ds_layout.outer, swizzle=k_ds_layout.inner)
        u0_vt_layout = cute.select(u0_layout, [1, 0, 2])
        s_u0 = storage.u0_buf.get_tensor(u0_layout.outer, swizzle=u0_layout.inner)
        s_u0_vt = storage.u0_buf.get_tensor(u0_vt_layout.outer, swizzle=u0_vt_layout.inner)
        if cutlass.const_expr(self.save_chunk_outputs):
            s_h_out = storage.h_out_buf.get_tensor(h_out_layout.outer, swizzle=h_out_layout.inner)
            u_out_vt_layout = cute.select(u_out_layout, [1, 0, 2])
            s_u_out = storage.u_out_buf.get_tensor(u_out_layout.outer, swizzle=u_out_layout.inner)
            s_u_out_vt = storage.u_out_buf.get_tensor(u_out_vt_layout.outer, swizzle=u_out_vt_layout.inner)
        s_gf = storage.gf_buf.get_tensor(gf_smem_layout)

        tx_bytes = 2 * CHUNK_SIZE * HEAD_SIZE * 2 + CHUNK_SIZE * self.value_tile * 2 + 2 * CHUNK_SIZE * 4
        num_state_wgs = 1 if self.single_state_owner else 2
        in_pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.in_barriers.data_ptr(),
            num_stages=self.in_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, num_state_wgs * (_WARP_GROUP_SIZE // 32)),
            tx_count=tx_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        if cutlass.const_expr(self.save_chunk_outputs):
            out_pipe = pipeline.PipelineAsync.create(
                barrier_storage=storage.out_barriers.data_ptr(),
                num_stages=self.out_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, num_state_wgs * _WARP_GROUP_SIZE),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32),
            )
        cute.arch.sync_threads()

        if wg == cutlass.Int32(0):
            cute.arch.setmaxregister_decrease(_K2_PRODUCER_REGS_V64 if self.single_state_owner else _K2_PRODUCER_REGS_V128)
            if warp_idx == cutlass.Int32(0):
                in_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.in_stages)
                w_smem, w_gmem = cpasync.tma_partition(
                    w_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(s_w, 0, 2),
                    cute.group_modes(cute.local_tile(w_tma, (CHUNK_SIZE, HEAD_SIZE), (0, 0, None)), 0, 2),
                )
                gf_smem, gf_gmem = cpasync.tma_partition(
                    gf_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(s_gf, 0, 2),
                    cute.group_modes(cute.local_tile(gf_tma, (2, CHUNK_SIZE), (0, 0, None)), 0, 2),
                )
                u0_base_view = cute.domain_offset((cutlass.Int32(0), v_start, cutlass.Int32(0)), u0_tma)

                for step in cutlass.range(seq_chunks, unroll=1):
                    g_chunk = chunk_base + step
                    vh_idx = g_chunk * num_v_heads + v_head
                    c_start = seq_start + step * cutlass.Int32(CHUNK_SIZE)
                    k_view = cute.domain_offset((c_start, cutlass.Int32(0), cutlass.Int32(0)), k_tma)
                    k_tile = cute.zipped_divide(k_view[None, None, q_head], (CHUNK_SIZE, HEAD_SIZE))[
                        ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
                    ]
                    u0_tile = cute.zipped_divide(u0_base_view[None, None, vh_idx], (CHUNK_SIZE, self.value_tile))[
                        ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
                    ]
                    st = in_prod.index
                    k_s, k_g_p = cpasync.tma_partition(
                        k_atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(s_k_sd[None, None, st], 0, 2),
                        cute.group_modes(k_tile, 0, 2),
                    )
                    u0_s, u0_g_p = cpasync.tma_partition(
                        u0_atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(s_u0[None, None, st], 0, 2),
                        cute.group_modes(u0_tile, 0, 2),
                    )
                    in_pipe.producer_acquire(in_prod)
                    bar = in_pipe.producer_get_barrier(in_prod)
                    cute.copy(k_atom, k_g_p, k_s, tma_bar_ptr=bar)
                    cute.copy(w_atom, w_gmem[(None, vh_idx)], w_smem[(None, st)], tma_bar_ptr=bar)
                    cute.copy(u0_atom, u0_g_p, u0_s, tma_bar_ptr=bar)
                    cute.copy(gf_atom, gf_gmem[(None, vh_idx)], gf_smem[(None, st)], tma_bar_ptr=bar)
                    in_pipe.producer_commit(in_prod)
                    in_prod.advance()

            elif warp_idx == cutlass.Int32(1):
                if cutlass.const_expr(self.save_chunk_outputs):
                    out_wait = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.out_stages)
                    out_rel = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.out_stages)
                    store_pipe = pipeline.PipelineTmaStore.create(
                        num_stages=self.out_stages,
                        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                    )
                    h_base_view = cute.domain_offset((v_start, cutlass.Int32(0), cutlass.Int32(0)), h_out_tma)
                    u_base_view = cute.domain_offset((cutlass.Int32(0), v_start, cutlass.Int32(0)), u_out_tma)

                    for lc in cutlass.range(seq_chunks, unroll=1):
                        g_chunk = chunk_base + lc
                        vh_idx = g_chunk * num_v_heads + v_head
                        out_pipe.consumer_wait(out_wait)

                        h_tile = cute.zipped_divide(h_base_view[None, None, vh_idx], (self.value_tile, HEAD_SIZE))[
                            ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
                        ]
                        u_tile = cute.zipped_divide(u_base_view[None, None, vh_idx], (CHUNK_SIZE, self.value_tile))[
                            ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
                        ]
                        h_smem, h_gmem = cpasync.tma_partition(
                            h_out_atom,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(s_h_out[None, None, out_wait.index], 0, 2),
                            cute.group_modes(h_tile, 0, 2),
                        )
                        u_smem, u_gmem = cpasync.tma_partition(
                            u_out_atom,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(s_u_out[None, None, out_wait.index], 0, 2),
                            cute.group_modes(u_tile, 0, 2),
                        )
                        cute.arch.fence_view_async_shared()
                        cute.copy(h_out_atom, h_smem, h_gmem)
                        cute.copy(u_out_atom, u_smem, u_gmem)
                        store_pipe.producer_commit()
                        if cutlass.const_expr(self.out_stages == 1):
                            store_pipe.producer_tail()
                            cute.arch.sync_warp()
                            out_pipe.consumer_release(out_rel)
                            out_rel.advance()
                        else:
                            if lc > cutlass.Int32(0):
                                store_pipe.producer_acquire()
                            cute.arch.sync_warp()
                            if lc > cutlass.Int32(0):
                                out_pipe.consumer_release(out_rel)
                                out_rel.advance()
                            if lc + cutlass.Int32(1) == seq_chunks:
                                store_pipe.producer_tail()
                                cute.arch.sync_warp()
                                out_pipe.consumer_release(out_rel)
                                out_rel.advance()
                        out_wait.advance()

        else:
            cute.arch.setmaxregister_increase(_K2_STATE_REGS_V64 if self.single_state_owner else _K2_STATE_REGS_V128)
            state_slab = wg - cutlass.Int32(1)
            shared_v_start = state_slab * cutlass.Int32(self.state_value_tile)
            state_v_start = v_start + shared_v_start

            state_thr = state_mma.get_slice(tid)
            tok64_thr = tok64_mma.get_slice(tid)
            token_coords = tok64_thr.partition_C(cute.make_identity_tensor((self.state_value_tile, CHUNK_SIZE)))
            state_acc = state_thr.make_fragment_C(state_thr.partition_shape_C((self.state_value_tile, HEAD_SIZE)))

            u0_s2r_atom = cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4),
                cutlass.BFloat16,
            )
            u0_s2r_copy = cute.make_tiled_copy_C(u0_s2r_atom, tok64_mma)
            u0_copy_thr = u0_s2r_copy.get_slice(tid)
            s_u0_wg_vt = cute.local_tile(s_u0_vt, (self.state_value_tile, CHUNK_SIZE), (state_slab, 0, None))

            if cutlass.const_expr(self.save_chunk_outputs):
                h_r2s_atom = cute.make_copy_atom(
                    warp.StMatrix8x8x16bOp(transpose=False, num_matrices=4),
                    cutlass.BFloat16,
                )
                h_r2s_copy = cute.make_tiled_copy_C(h_r2s_atom, state_mma)
                h_copy_thr = h_r2s_copy.get_slice(tid)
                s_h_wg = cute.local_tile(s_h_out, (self.state_value_tile, HEAD_SIZE), (state_slab, 0, None))

                u_r2s_atom = cute.make_copy_atom(
                    warp.StMatrix8x8x16bOp(transpose=True, num_matrices=4),
                    cutlass.BFloat16,
                )
                u_r2s_copy = cute.make_tiled_copy_C(u_r2s_atom, tok64_mma)
                u_copy_thr = u_r2s_copy.get_slice(tid)
                s_u_wg_vt = cute.local_tile(s_u_out_vt, (self.state_value_tile, CHUNK_SIZE), (state_slab, 0, None))

            if cutlass.const_expr(self.has_initial_state):
                init_slot = seq
                has_valid_init = cutlass.Boolean(True)
                if cutlass.const_expr(self.use_initial_state_indices):
                    init_slot = cutlass.Int32(initial_state_indices[seq])
                    has_valid_init = init_slot >= cutlass.Int32(0)
                if has_valid_init:
                    init_coords = state_thr.partition_C(cute.make_identity_tensor((self.state_value_tile, HEAD_SIZE)))
                    _load_state_cs_f32x2(state_acc, init_coords, initial_state, init_slot, v_head, state_v_start)
                else:
                    state_acc.fill(0.0)
            else:
                state_acc.fill(0.0)

            in_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.in_stages)
            if cutlass.const_expr(self.save_chunk_outputs):
                out_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.out_stages)

            for lc in cutlass.range(seq_chunks, unroll=1):
                c_start = seq_start + lc * cutlass.Int32(CHUNK_SIZE)
                valid_t = cutlass.Int32(CHUNK_SIZE)
                if lc + cutlass.Int32(1) == seq_chunks:
                    valid_t = seq_end - c_start

                ready = in_pipe.consumer_try_wait(in_cons)
                # The previous update has retired, so packing S needs no input from this stage.
                state_a = _make_acc_into_op(state_acc, tok64_mma)
                _fence_register_fragment(state_a)
                in_pipe.consumer_wait(in_cons, ready)
                st = in_cons.index

                sw_acc = tok64_thr.make_fragment_C(tok64_thr.partition_shape_C((self.state_value_tile, CHUNK_SIZE)))
                w_b = tok64_thr.make_fragment_B(tok64_thr.partition_B(s_w[None, None, st]))
                warpgroup.fence()
                _wgmma_gemm(tok64_mma, sw_acc, state_a, w_b, False)
                warpgroup.commit_group()

                # Each four-element accumulator group covers two distinct tokens.
                tail = cute.make_rmem_tensor((16,), cutlass.Float32)
                for pair in cutlass.range_constexpr(8):
                    _, p_ti0 = token_coords[4 * pair]
                    td0, td1 = _load_gf_pair(s_gf, 1, p_ti0, st)
                    tail[2 * pair] = td0
                    tail[2 * pair + 1] = td1

                # Retiling describes SW's layout only. Load U_0 and decay S before acquiring
                # out_pipe so a single output stage drains behind SW work without stalling.
                u0_src_raw = u0_copy_thr.partition_S(s_u0_wg_vt[(None, None, st)])
                u0_src = cute.make_tensor(u0_src_raw.iterator.align(16), u0_src_raw.layout)
                sw_retiled = u0_copy_thr.retile(sw_acc)
                u0_frag = cute.make_fragment_like(sw_retiled, cutlass.BFloat16)
                cute.copy(u0_s2r_copy, u0_src, u0_frag)

                chunk_decay = s_gf[cutlass.Int32(0), valid_t - cutlass.Int32(1), st]
                if cutlass.const_expr(self.fold_scale):
                    chunk_decay = chunk_decay * inv_scale
                for dec_i in cutlass.range(cute.size(state_acc), unroll_full=True):
                    state_acc[dec_i] = state_acc[dec_i] * chunk_decay

                # Publish the pre-decay state while SW is in flight.
                if cutlass.const_expr(self.save_chunk_outputs):
                    out_pipe.producer_acquire(out_prod)
                    state_a_as_acc = cute.make_tensor(state_a.iterator, state_acc.layout)
                    h_pub = h_copy_thr.retile(state_a_as_acc)
                    h_dst_raw = h_copy_thr.partition_D(s_h_wg[(None, None, out_prod.index)])
                    h_dst = cute.make_tensor(h_dst_raw.iterator.align(16), h_dst_raw.layout)
                    cute.copy(h_r2s_copy, h_pub, h_dst)

                warpgroup.wait_group(0)
                sw_retiled.store(u0_frag.load().to(cutlass.Float32) - sw_retiled.load())

                if cutlass.const_expr(self.save_chunk_outputs):
                    u_src = u_copy_thr.retile(sw_acc)
                    u_pub = cute.make_fragment_like(u_src, cutlass.BFloat16)

                # Scale U by tail decay and launch S += U_dec @ K FIRST, then overlap StMatrix(s_u_out).
                if valid_t < cutlass.Int32(CHUNK_SIZE):
                    for base in cutlass.range_constexpr(0, cute.size(sw_acc), 4):
                        _, ti0 = token_coords[base]
                        _, ti1 = token_coords[base + 1]
                        if ti0 >= valid_t:
                            sw_acc[base] = cutlass.Float32(0.0)
                            sw_acc[base + 2] = cutlass.Float32(0.0)
                        if ti1 >= valid_t:
                            sw_acc[base + 1] = cutlass.Float32(0.0)
                            sw_acc[base + 3] = cutlass.Float32(0.0)
                if cutlass.const_expr(self.save_chunk_outputs):
                    u_pub.store(u_src.load().to(cutlass.BFloat16))
                for base in cutlass.range_constexpr(0, cute.size(sw_acc), 4):
                    td0 = tail[base // 2]
                    td1 = tail[base // 2 + 1]
                    sw_acc[base] = sw_acc[base] * td0
                    sw_acc[base + 1] = sw_acc[base + 1] * td1
                    sw_acc[base + 2] = sw_acc[base + 2] * td0
                    sw_acc[base + 3] = sw_acc[base + 3] * td1

                val_dec_a = _make_acc_into_op(sw_acc, state_mma)
                k_ds_op = state_thr.make_fragment_B(state_thr.partition_B(s_k_ds[None, None, st]))
                _fence_register_fragment(val_dec_a)
                _fence_register_fragment(state_acc)
                warpgroup.fence()
                _wgmma_gemm(state_mma, state_acc, val_dec_a, k_ds_op, True)
                warpgroup.commit_group()

                if cutlass.const_expr(self.save_chunk_outputs):
                    u_dst_raw = u_copy_thr.partition_D(s_u_wg_vt[(None, None, out_prod.index)])
                    u_dst = cute.make_tensor(u_dst_raw.iterator.align(16), u_dst_raw.layout)
                    cute.copy(u_r2s_copy, u_pub, u_dst)
                    cute.arch.fence_proxy("async.shared", space="cta")
                    out_pipe.producer_commit(out_prod)
                    out_prod.advance()

                warpgroup.wait_group(0)

                in_pipe.consumer_release(in_cons)
                in_cons.advance()

            if cutlass.const_expr(self.store_final_state):
                final_slot = seq
                should_store = cutlass.Boolean(True)
                if cutlass.const_expr(self.use_final_state_indices):
                    final_slot = cutlass.Int32(final_state_indices[seq])
                    should_store = final_slot >= cutlass.Int32(0)
                if should_store:
                    final_coords = state_thr.partition_C(cute.make_identity_tensor((self.state_value_tile, HEAD_SIZE)))
                    _store_state_cs_f32x2(state_acc, final_coords, final_state, final_slot, v_head, state_v_start)


class GDNOutputKernel:
    """Persistent 256-thread output with three H/U/GF stages and two Q/A/O stages."""

    def __init__(
        self,
        *,
        gva_ratio: int = 1,
        single_sequence: bool = False,
        strided_inputs: bool = False,
        fold_scale: bool = False,
    ) -> None:
        self.gva_ratio = gva_ratio
        self.single_sequence = single_sequence
        self.strided_inputs = strided_inputs
        self.fold_scale = fold_scale
        self.hug_stages = 3
        self.a_stages = 2
        self.a_bytes = CHUNK_SIZE * CHUNK_SIZE * 2

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        ws_h: cute.Tensor,
        ws_aqk: cute.Tensor,
        ws_u: cute.Tensor,
        ws_g_factors: cute.Tensor,
        chunk_starts: cute.Tensor,
        chunk_valid_lens: cute.Tensor,
        output: cute.Tensor,
        total_tokens: cutlass.Int32,
        total_chunks: cutlass.Int32,
        num_q_heads: cutlass.Int32,
        num_v_heads: cutlass.Int32,
        sm_count: cutlass.Int32,
        scale: cutlass.Float32,
        stream: cuda.CUstream,
    ) -> None:
        qh_op = warpgroup.MmaF16BF16Op(
            cutlass.BFloat16,
            cutlass.Float32,
            (CHUNK_SIZE, VALUE_SIZE, _WGMMA_K),
            warpgroup.OperandSource.SMEM,
            OperandMajorMode.K,
            OperandMajorMode.K,
        )
        au_op = warpgroup.MmaF16BF16Op(
            cutlass.BFloat16,
            cutlass.Float32,
            (CHUNK_SIZE, VALUE_SIZE, _WGMMA_K),
            warpgroup.OperandSource.SMEM,
            OperandMajorMode.K,
            OperandMajorMode.MN,
        )
        qh_mma = cute.make_tiled_mma(cute.make_mma_atom(qh_op), cute.make_layout((1, 1, 1)))
        au_mma = cute.make_tiled_mma(cute.make_mma_atom(au_op), cute.make_layout((1, 1, 1)))

        op_atom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, cutlass.BFloat16)
        q_layout = cute.tile_to_shape(op_atom, (CHUNK_SIZE, HEAD_SIZE, _K3_Q_STAGES), (0, 1, 2))
        h_layout = cute.tile_to_shape(op_atom, (VALUE_SIZE, HEAD_SIZE, self.hug_stages), (0, 1, 2))
        u_layout = cute.tile_to_shape(op_atom, (CHUNK_SIZE, VALUE_SIZE, self.hug_stages), (0, 1, 2))
        aqk_layout = cute.tile_to_shape(op_atom, (CHUNK_SIZE, CHUNK_SIZE, self.a_stages), (0, 1, 2))
        out_layout = cute.tile_to_shape(op_atom, (CHUNK_SIZE, VALUE_SIZE, _K3_OUT_STAGES), (0, 1, 2))
        gf_layout = cute.make_layout((2, CHUNK_SIZE, self.hug_stages), stride=(CHUNK_SIZE, 1, 2 * CHUNK_SIZE))

        q_heads = cute.size(q, mode=[1])
        v_heads = cute.size(output, mode=[1])
        token_extent = cute.size(q, mode=[0])
        if cutlass.const_expr(self.strided_inputs):
            q_g = cute.make_tensor(
                q.iterator,
                cute.make_layout((token_extent, HEAD_SIZE, q_heads), stride=(q.stride[0], 1, q.stride[1])),
            )
        else:
            q_g = cute.make_tensor(
                q.iterator,
                cute.make_layout((token_extent, HEAD_SIZE, q_heads), stride=(q_heads * HEAD_SIZE, 1, HEAD_SIZE)),
            )
        out_g = cute.make_tensor(
            output.iterator,
            cute.make_layout((token_extent, VALUE_SIZE, v_heads), stride=(v_heads * VALUE_SIZE, 1, VALUE_SIZE)),
        )

        vh_chunks = total_chunks * num_v_heads
        h_g = cute.make_tensor(
            ws_h.iterator,
            cute.make_layout((VALUE_SIZE, HEAD_SIZE, vh_chunks), stride=(HEAD_SIZE, 1, VALUE_SIZE * HEAD_SIZE)),
        )
        u_g = cute.make_tensor(
            ws_u.iterator,
            cute.make_layout((CHUNK_SIZE, VALUE_SIZE, vh_chunks), stride=(VALUE_SIZE, 1, CHUNK_SIZE * VALUE_SIZE)),
        )
        aqk_g = cute.make_tensor(
            ws_aqk.iterator,
            cute.make_layout((CHUNK_SIZE, CHUNK_SIZE, vh_chunks), stride=(CHUNK_SIZE, 1, CHUNK_SIZE * CHUNK_SIZE)),
        )
        gf_g = cute.make_tensor(
            ws_g_factors.iterator,
            cute.make_layout((2, CHUNK_SIZE, vh_chunks), stride=(CHUNK_SIZE, 1, 2 * CHUNK_SIZE)),
        )

        q_atom, q_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), q_g, cute.slice_(q_layout, (None, None, 0)), (CHUNK_SIZE, HEAD_SIZE)
        )
        h_atom, h_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), h_g, cute.slice_(h_layout, (None, None, 0)), (VALUE_SIZE, HEAD_SIZE)
        )
        u_atom, u_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), u_g, cute.slice_(u_layout, (None, None, 0)), (CHUNK_SIZE, VALUE_SIZE)
        )
        aqk_atom, aqk_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), aqk_g, cute.slice_(aqk_layout, (None, None, 0)), (CHUNK_SIZE, CHUNK_SIZE)
        )
        gf_atom, gf_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), gf_g, cute.slice_(gf_layout, (None, None, 0)), (2, CHUNK_SIZE)
        )
        out_atom, out_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), out_g, cute.slice_(out_layout, (None, None, 0)), (CHUNK_SIZE, VALUE_SIZE)
        )

        @cute.struct
        class SharedStorage:
            q_buf: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(q_layout)], 1024]
            h_buf: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(h_layout)], 1024]
            u_buf: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(u_layout)], 1024]
            aqk_buf: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(aqk_layout)], 1024]
            out_buf: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(out_layout)], 1024]
            gf_buf: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, cute.cosize(gf_layout)], 128]
            q_barriers: cute.struct.MemRange[cutlass.Int64, 2 * _K3_Q_STAGES]
            hu_barriers: cute.struct.MemRange[cutlass.Int64, 2 * self.hug_stages]
            a_barriers: cute.struct.MemRange[cutlass.Int64, 2 * self.a_stages]
            out_barriers: cute.struct.MemRange[cutlass.Int64, 2 * _K3_OUT_STAGES]

        total_q_tiles = total_chunks * num_q_heads
        num_ctas = total_q_tiles
        if num_ctas > sm_count:
            num_ctas = sm_count

        self.shared_storage = SharedStorage
        self.kernel(
            q_atom,
            q_tma,
            h_atom,
            h_tma,
            u_atom,
            u_tma,
            aqk_atom,
            aqk_tma,
            gf_atom,
            gf_tma,
            out_atom,
            out_tma,
            chunk_starts,
            chunk_valid_lens,
            output,
            total_tokens,
            total_q_tiles,
            num_q_heads,
            num_v_heads,
            scale,
            qh_mma,
            au_mma,
            q_layout,
            h_layout,
            u_layout,
            aqk_layout,
            out_layout,
            gf_layout,
        ).launch(
            grid=(num_ctas, 1, 1),
            block=(2 * _WARP_GROUP_SIZE, 1, 1),
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        q_atom: cute.CopyAtom,
        q_tma: cute.Tensor,
        h_atom: cute.CopyAtom,
        h_tma: cute.Tensor,
        u_atom: cute.CopyAtom,
        u_tma: cute.Tensor,
        aqk_atom: cute.CopyAtom,
        aqk_tma: cute.Tensor,
        gf_atom: cute.CopyAtom,
        gf_tma: cute.Tensor,
        out_atom: cute.CopyAtom,
        out_tma: cute.Tensor,
        chunk_starts: cute.Tensor,
        chunk_valid_lens: cute.Tensor,
        output: cute.Tensor,
        total_tokens: cutlass.Int32,
        total_q_tiles: cutlass.Int32,
        num_q_heads: cutlass.Int32,
        num_v_heads: cutlass.Int32,
        scale: cutlass.Float32,
        qh_mma: cute.TiledMma,
        au_mma: cute.TiledMma,
        q_layout: cute.ComposedLayout,
        h_layout: cute.ComposedLayout,
        u_layout: cute.ComposedLayout,
        aqk_layout: cute.ComposedLayout,
        out_layout: cute.ComposedLayout,
        gf_layout: cute.Layout,
    ) -> None:
        thread, _, _ = cute.arch.thread_idx()
        cta_id, _, _ = cute.arch.block_idx()
        num_ctas, _, _ = cute.arch.grid_dim()
        wg = cute.arch.make_warp_uniform(thread // _WARP_GROUP_SIZE)
        tid = thread - wg * _WARP_GROUP_SIZE
        warp_idx = cute.arch.make_warp_uniform(tid // 32)
        lane_idx = tid % cutlass.Int32(32)
        gva_ratio = cutlass.Int32(self.gva_ratio)

        allocator = _SMEM_ALLOCATOR()
        storage = allocator.allocate(self.shared_storage)
        s_q = storage.q_buf.get_tensor(q_layout.outer, swizzle=q_layout.inner)
        s_h = storage.h_buf.get_tensor(h_layout.outer, swizzle=h_layout.inner)
        u_ds_layout = cute.select(u_layout, [1, 0, 2])
        s_u = storage.u_buf.get_tensor(u_layout.outer, swizzle=u_layout.inner)
        s_u_ds = storage.u_buf.get_tensor(u_ds_layout.outer, swizzle=u_ds_layout.inner)
        s_aqk = storage.aqk_buf.get_tensor(aqk_layout.outer, swizzle=aqk_layout.inner)
        s_out = storage.out_buf.get_tensor(out_layout.outer, swizzle=out_layout.inner)
        s_gf = storage.gf_buf.get_tensor(gf_layout)

        q_pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.q_barriers.data_ptr(),
            num_stages=_K3_Q_STAGES,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, _WARP_GROUP_SIZE // 32),
            tx_count=_K3_Q_TX_BYTES,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        hu_pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.hu_barriers.data_ptr(),
            num_stages=self.hug_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, _WARP_GROUP_SIZE // 32),
            tx_count=_K3_HU_TX_BYTES - self.a_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        a_pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.a_barriers.data_ptr(),
            num_stages=self.a_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, _WARP_GROUP_SIZE // 32),
            tx_count=self.a_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        out_pipe = pipeline.PipelineAsync.create(
            barrier_storage=storage.out_barriers.data_ptr(),
            num_stages=_K3_OUT_STAGES,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, _WARP_GROUP_SIZE),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32),
        )
        cute.arch.sync_threads()

        if wg == cutlass.Int32(0):
            cute.arch.setmaxregister_decrease(_K2_PRODUCER_REGS_V64)
            if warp_idx == cutlass.Int32(0):
                q_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, _K3_Q_STAGES)
                hu_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.hug_stages)
                a_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.a_stages)
                h_smem, h_gmem = cpasync.tma_partition(
                    h_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(s_h, 0, 2),
                    cute.group_modes(cute.local_tile(h_tma, (VALUE_SIZE, HEAD_SIZE), (0, 0, None)), 0, 2),
                )
                u_smem, u_gmem = cpasync.tma_partition(
                    u_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(s_u, 0, 2),
                    cute.group_modes(cute.local_tile(u_tma, (CHUNK_SIZE, VALUE_SIZE), (0, 0, None)), 0, 2),
                )
                aqk_smem, aqk_gmem = cpasync.tma_partition(
                    aqk_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(s_aqk, 0, 2),
                    cute.group_modes(cute.local_tile(aqk_tma, (CHUNK_SIZE, CHUNK_SIZE), (0, 0, None)), 0, 2),
                )
                gf_smem, gf_gmem = cpasync.tma_partition(
                    gf_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(s_gf, 0, 2),
                    cute.group_modes(cute.local_tile(gf_tma, (2, CHUNK_SIZE), (0, 0, None)), 0, 2),
                )

                for tile_step in cutlass.range(cta_id, total_q_tiles, num_ctas, unroll=1):
                    q_tile_idx = total_q_tiles - cutlass.Int32(1) - tile_step
                    chunk_idx = q_tile_idx // num_q_heads
                    q_head = q_tile_idx - chunk_idx * num_q_heads

                    chunk_start = cutlass.Int32(0)
                    valid_tokens = cutlass.Int32(0)
                    if cutlass.const_expr(self.single_sequence):
                        chunk_start = chunk_idx * cutlass.Int32(CHUNK_SIZE)
                        rem = total_tokens - chunk_start
                        valid_tokens = cutlass.Int32(CHUNK_SIZE)
                        if rem < valid_tokens:
                            valid_tokens = rem
                    else:
                        valid_tokens = cutlass.Int32(chunk_valid_lens[chunk_idx])
                        if valid_tokens > cutlass.Int32(0):
                            chunk_start = cutlass.Int32(chunk_starts[chunk_idx])

                    if valid_tokens > cutlass.Int32(0):
                        q_view = cute.domain_offset((chunk_start, cutlass.Int32(0), cutlass.Int32(0)), q_tma)
                        q_tile = cute.zipped_divide(q_view[None, None, q_head], (CHUNK_SIZE, HEAD_SIZE))[
                            ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
                        ]
                        q_s, q_g_p = cpasync.tma_partition(
                            q_atom,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(s_q[None, None, q_prod.index], 0, 2),
                            cute.group_modes(q_tile, 0, 2),
                        )
                        q_pipe.producer_acquire(q_prod)
                        bar_q = q_pipe.producer_get_barrier(q_prod)
                        cute.copy(q_atom, q_g_p, q_s, tma_bar_ptr=bar_q)
                        q_pipe.producer_commit(q_prod)
                        q_prod.advance()

                        for r in cutlass.range(self.gva_ratio, unroll=1):
                            v_head = q_head * gva_ratio + r
                            vh_idx = chunk_idx * num_v_heads + v_head
                            hu_st = hu_prod.index
                            hu_pipe.producer_acquire(hu_prod)
                            bar_hu = hu_pipe.producer_get_barrier(hu_prod)
                            cute.copy(h_atom, h_gmem[(None, vh_idx)], h_smem[(None, hu_st)], tma_bar_ptr=bar_hu)
                            cute.copy(u_atom, u_gmem[(None, vh_idx)], u_smem[(None, hu_st)], tma_bar_ptr=bar_hu)
                            cute.copy(gf_atom, gf_gmem[(None, vh_idx)], gf_smem[(None, hu_st)], tma_bar_ptr=bar_hu)
                            hu_pipe.producer_commit(hu_prod)
                            hu_prod.advance()
                            a_pipe.producer_acquire(a_prod)
                            bar_a = a_pipe.producer_get_barrier(a_prod)
                            cute.copy(aqk_atom, aqk_gmem[(None, vh_idx)], aqk_smem[(None, a_prod.index)], tma_bar_ptr=bar_a)
                            a_pipe.producer_commit(a_prod)
                            a_prod.advance()

            elif warp_idx == cutlass.Int32(1):
                out_wait = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, _K3_OUT_STAGES)
                out_rel = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, _K3_OUT_STAGES)
                store_pipe = pipeline.PipelineTmaStore.create(
                    num_stages=_K3_OUT_STAGES,
                    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                )
                tma_in_flight = cutlass.Int32(0)

                for tile_step in cutlass.range(cta_id, total_q_tiles, num_ctas, unroll=1):
                    q_tile_idx = total_q_tiles - cutlass.Int32(1) - tile_step
                    chunk_idx = q_tile_idx // num_q_heads
                    q_head = q_tile_idx - chunk_idx * num_q_heads

                    chunk_start = cutlass.Int32(0)
                    valid_tokens = cutlass.Int32(0)
                    if cutlass.const_expr(self.single_sequence):
                        chunk_start = chunk_idx * cutlass.Int32(CHUNK_SIZE)
                        rem = total_tokens - chunk_start
                        valid_tokens = cutlass.Int32(CHUNK_SIZE)
                        if rem < valid_tokens:
                            valid_tokens = rem
                    else:
                        valid_tokens = cutlass.Int32(chunk_valid_lens[chunk_idx])
                        if valid_tokens > cutlass.Int32(0):
                            chunk_start = cutlass.Int32(chunk_starts[chunk_idx])

                    if valid_tokens > cutlass.Int32(0):
                        for r in cutlass.range(self.gva_ratio, unroll=1):
                            v_head = q_head * gva_ratio + r
                            out_pipe.consumer_wait(out_wait)
                            if valid_tokens == cutlass.Int32(CHUNK_SIZE):
                                o_view = cute.domain_offset((chunk_start, cutlass.Int32(0), cutlass.Int32(0)), out_tma)
                                o_tile = cute.zipped_divide(o_view[None, None, v_head], (CHUNK_SIZE, VALUE_SIZE))[
                                    ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
                                ]
                                o_smem, o_gmem = cpasync.tma_partition(
                                    out_atom,
                                    0,
                                    cute.make_layout(1),
                                    cute.group_modes(s_out[None, None, out_wait.index], 0, 2),
                                    cute.group_modes(o_tile, 0, 2),
                                )
                                cute.arch.fence_view_async_shared()
                                cute.copy(out_atom, o_smem, o_gmem)
                                store_pipe.producer_commit()
                                if tma_in_flight > cutlass.Int32(0):
                                    store_pipe.producer_acquire()
                                    cute.arch.sync_warp()
                                    out_pipe.consumer_release(out_rel)
                                    out_rel.advance()
                                else:
                                    tma_in_flight = cutlass.Int32(1)
                            else:
                                if tma_in_flight > cutlass.Int32(0):
                                    store_pipe.producer_tail()
                                    cute.arch.sync_warp()
                                    out_pipe.consumer_release(out_rel)
                                    out_rel.advance()
                                    tma_in_flight = cutlass.Int32(0)
                                _store_output_tail(
                                    s_out,
                                    output,
                                    out_wait.index,
                                    chunk_start,
                                    valid_tokens,
                                    v_head,
                                    cutlass.Int32(0),
                                    lane_idx,
                                    VALUE_SIZE,
                                )
                                cute.arch.sync_warp()
                                out_pipe.consumer_release(out_rel)
                                out_rel.advance()
                            out_wait.advance()

                if tma_in_flight > cutlass.Int32(0):
                    store_pipe.producer_tail()
                    cute.arch.sync_warp()
                    out_pipe.consumer_release(out_rel)
                    out_rel.advance()

        else:
            cute.arch.setmaxregister_increase(_K2_STATE_REGS_V64)
            qh_thr = qh_mma.get_slice(tid)
            au_thr = au_mma.get_slice(tid)
            out_acc = qh_thr.make_fragment_C(qh_thr.partition_shape_C((CHUNK_SIZE, VALUE_SIZE)))
            out_coords = qh_thr.partition_C(cute.make_identity_tensor((CHUNK_SIZE, VALUE_SIZE)))

            out_r2s_atom = cute.make_copy_atom(
                warp.StMatrix8x8x16bOp(transpose=False, num_matrices=4),
                cutlass.BFloat16,
            )
            out_r2s_copy = cute.make_tiled_copy_C(out_r2s_atom, qh_mma)
            out_copy_thr = out_r2s_copy.get_slice(tid)
            out_src = out_copy_thr.retile(out_acc)
            out_pub = cute.make_fragment_like(out_src, cutlass.BFloat16)
            r0_out, _ = out_coords[0]
            r2_out, _ = out_coords[2]

            q_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, _K3_Q_STAGES)
            hu_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.hug_stages)
            a_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.a_stages)
            out_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, _K3_OUT_STAGES)
            has_pending_out = cutlass.Boolean(False)

            for tile_step in cutlass.range(cta_id, total_q_tiles, num_ctas, unroll=1):
                q_tile_idx = total_q_tiles - cutlass.Int32(1) - tile_step
                chunk_idx = q_tile_idx // num_q_heads

                valid_tokens = cutlass.Int32(0)
                if cutlass.const_expr(self.single_sequence):
                    chunk_start = chunk_idx * cutlass.Int32(CHUNK_SIZE)
                    rem = total_tokens - chunk_start
                    valid_tokens = cutlass.Int32(CHUNK_SIZE)
                    if rem < valid_tokens:
                        valid_tokens = rem
                else:
                    valid_tokens = cutlass.Int32(chunk_valid_lens[chunk_idx])

                if valid_tokens > cutlass.Int32(0):
                    q_ready = q_pipe.consumer_try_wait(q_cons)
                    q_pipe.consumer_wait(q_cons, q_ready)
                    q_st = q_cons.index
                    q_op_a = qh_thr.make_fragment_A(qh_thr.partition_A(s_q[None, None, q_st]))

                    for r in cutlass.range(self.gva_ratio, unroll=1):
                        hu_ready = hu_pipe.consumer_try_wait(hu_cons)
                        hu_pipe.consumer_wait(hu_cons, hu_ready)
                        hu_st = hu_cons.index

                        h_op_b = qh_thr.make_fragment_B(qh_thr.partition_B(s_h[None, None, hu_st]))
                        aqk_op_a = au_thr.make_fragment_A(au_thr.partition_A(s_aqk[None, None, a_cons.index]))
                        u_op_b = au_thr.make_fragment_B(au_thr.partition_B(s_u_ds[None, None, hu_st]))

                        warpgroup.fence()
                        _wgmma_gemm(qh_mma, out_acc, q_op_a, h_op_b, False)
                        warpgroup.commit_group()

                        # Overlap previous head's StMatrix + out_pipe commit + current gs0/gs2 load with Q@H^T WGMMA!
                        if has_pending_out:
                            out_pipe.producer_acquire(out_prod)
                            out_dst_raw = out_copy_thr.partition_D(s_out[None, None, out_prod.index])
                            out_dst = cute.make_tensor(out_dst_raw.iterator.align(16), out_dst_raw.layout)
                            cute.copy(out_r2s_copy, out_pub, out_dst)
                            cute.arch.fence_proxy("async.shared", space="cta")
                            out_pipe.producer_commit(out_prod)
                            out_prod.advance()

                        if cutlass.const_expr(self.fold_scale):
                            gs0 = s_gf[cutlass.Int32(0), r0_out, hu_st]
                            gs2 = s_gf[cutlass.Int32(0), r2_out, hu_st]
                        else:
                            gs0 = s_gf[cutlass.Int32(0), r0_out, hu_st] * scale
                            gs2 = s_gf[cutlass.Int32(0), r2_out, hu_st] * scale
                        a_ready = a_pipe.consumer_try_wait(a_cons)
                        warpgroup.wait_group(0)

                        # Release Q immediately after the last head's Q@H^T retires so Warp 0 prefetches Q/H/U.
                        if r + cutlass.Int32(1) == gva_ratio:
                            q_pipe.consumer_release(q_cons)
                            q_cons.advance()

                        for base in cutlass.range_constexpr(0, cute.size(out_acc), 4):
                            out_acc[base] = out_acc[base] * gs0
                            out_acc[base + 1] = out_acc[base + 1] * gs0
                            out_acc[base + 2] = out_acc[base + 2] * gs2
                            out_acc[base + 3] = out_acc[base + 3] * gs2

                        a_pipe.consumer_wait(a_cons, a_ready)
                        _fence_register_fragment(out_acc)
                        warpgroup.fence()
                        _wgmma_gemm(au_mma, out_acc, aqk_op_a, u_op_b, True)
                        warpgroup.commit_group()
                        warpgroup.wait_group(0)

                        hu_pipe.consumer_release(hu_cons)
                        hu_cons.advance()
                        a_pipe.consumer_release(a_cons)
                        a_cons.advance()

                        out_pub.store(out_src.load().to(cutlass.BFloat16))
                        has_pending_out = cutlass.Boolean(True)

            if has_pending_out:
                out_pipe.producer_acquire(out_prod)
                out_dst_raw = out_copy_thr.partition_D(s_out[None, None, out_prod.index])
                out_dst = cute.make_tensor(out_dst_raw.iterator.align(16), out_dst_raw.layout)
                cute.copy(out_r2s_copy, out_pub, out_dst)
                cute.arch.fence_proxy("async.shared", space="cta")
                out_pipe.producer_commit(out_prod)
                out_prod.advance()


@cute.jit
def _claim_output(
    p: cute.Pointer,
    last: cutlass.Boolean,
    num_owners: cutlass.Int32,
    limit: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_sequences: cutlass.Int32,
    seq_chunk_offsets: cute.Tensor,
    single_sequence: cutlass.Constexpr[bool],
    ready_width: cutlass.Constexpr[int],
) -> cutlass.Int32:
    """One scheduler lane steals ready tickets, then joins the parallel drain."""
    ticket = cutlass.Int32(-1)
    left = cutlass.Int32(256)
    while left > cutlass.Int32(0):
        # The final completion RMW acquires all State stores. Other CTAs acquire
        # its result here, including those already polling when State finishes.
        if last or _acquire(p + 1) >= num_owners:
            # A concurrent ready-only CAS and this add serialize on the same word.
            candidate = _inc(p + 2)
            if candidate < limit:
                ticket = candidate
            left = cutlass.Int32(0)
        else:
            candidate = _peek(p + 2)
            if candidate >= limit:
                left = cutlass.Int32(0)
            else:
                chunk = candidate // num_q_heads
                q_head = candidate - chunk * num_q_heads
                seq = cutlass.Int32(0)
                base = cutlass.Int32(0)
                if cutlass.const_expr(not single_sequence):
                    for j in cutlass.range(1, num_sequences, unroll=1):
                        offset = cutlass.Int32(seq_chunk_offsets[j])
                        if offset <= chunk:
                            seq = j
                            base = offset
                lc = chunk - base

                # ready[original sequence, v_head, value tile] counts completed local chunks.
                first = (seq * num_q_heads + q_head) * cutlass.Int32(ready_width)
                ready = cutlass.Boolean(True)
                for slab in cutlass.range_constexpr(ready_width):
                    if _acquire(p + 3 + first + slab) <= lc:
                        ready = cutlass.Boolean(False)
                if ready:
                    if _cas_next(p + 2, candidate) == candidate:
                        ticket = candidate
                        left = cutlass.Int32(0)
                if left > cutlass.Int32(0):
                    _sleep64()
                    # Only retire to make room for unadmitted owners. Once all
                    # roles are claimed, State can finish independently of Output.
                    if _peek(p) < num_owners:
                        left = left - cutlass.Int32(1)
                    elif not ready:
                        # Two 64 ns requests on a blocked head, one on a lost CAS.
                        _sleep64()
    return ticket


class GDNStateOutputKernel(GDNStateKernel):
    """One grid of State owners and ready-only Output workers, with a final guaranteed drain."""

    def __init__(self, *, gva_ratio: int, **kwargs) -> None:
        super().__init__(save_chunk_outputs=True, **kwargs)
        self.gva_ratio = gva_ratio
        self.ready_width = gva_ratio * (VALUE_SIZE // self.value_tile)
        self.hug_stages = 3
        self.a_stages = 2
        self.a_bytes = CHUNK_SIZE * CHUNK_SIZE * 2

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        ws_w: cute.Tensor,
        ws_u0: cute.Tensor,
        ws_g_factors: cute.Tensor,
        ws_h: cute.Tensor,
        ws_aqk: cute.Tensor,
        cu_seqlens: cute.Tensor,
        seq_chunk_offsets: cute.Tensor,
        chunk_starts: cute.Tensor,
        chunk_valid_lens: cute.Tensor,
        initial_state_indices: cute.Tensor,
        final_state_indices: cute.Tensor,
        initial_state: cute.Tensor,
        final_state: cute.Tensor,
        output: cute.Tensor,
        control: cute.Tensor,
        num_sequences: cutlass.Int32,
        num_q_heads: cutlass.Int32,
        num_v_heads: cutlass.Int32,
        total_tokens: cutlass.Int32,
        total_chunks: cutlass.Int32,
        sm_count: cutlass.Int32,
        scale: cutlass.Float32,
        stream: cuda.CUstream,
    ) -> None:
        state_op = warpgroup.MmaF16BF16Op(
            cutlass.BFloat16,
            cutlass.Float32,
            (self.state_value_tile, HEAD_SIZE, _WGMMA_K),
            warpgroup.OperandSource.RMEM,
            OperandMajorMode.K,
            OperandMajorMode.MN,
        )
        tok64_op = warpgroup.MmaF16BF16Op(
            cutlass.BFloat16,
            cutlass.Float32,
            (self.state_value_tile, CHUNK_SIZE, _WGMMA_K),
            warpgroup.OperandSource.RMEM,
            OperandMajorMode.K,
            OperandMajorMode.K,
        )
        state_mma = cute.make_tiled_mma(cute.make_mma_atom(state_op), cute.make_layout((1, 1, 1)))
        tok64_mma = cute.make_tiled_mma(cute.make_mma_atom(tok64_op), cute.make_layout((1, 1, 1)))

        op_atom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, cutlass.BFloat16)
        qk_layout = cute.tile_to_shape(op_atom, (CHUNK_SIZE, HEAD_SIZE, self.in_stages), (0, 1, 2))
        u0_layout = cute.tile_to_shape(op_atom, (CHUNK_SIZE, self.value_tile, self.in_stages), (0, 1, 2))
        h_out_layout = cute.tile_to_shape(op_atom, (self.value_tile, HEAD_SIZE, self.out_stages), (0, 1, 2))
        u_out_layout = cute.tile_to_shape(op_atom, (CHUNK_SIZE, self.value_tile, self.out_stages), (0, 1, 2))
        gf_smem_layout = cute.make_layout(
            (2, CHUNK_SIZE, self.in_stages),
            stride=(CHUNK_SIZE, 1, 2 * CHUNK_SIZE),
        )

        vh_chunks = total_chunks * num_v_heads
        ws_key_g_layout = cute.make_layout(
            (CHUNK_SIZE, HEAD_SIZE, vh_chunks),
            stride=(HEAD_SIZE, 1, CHUNK_SIZE * HEAD_SIZE),
        )
        ws_h_g_layout = cute.make_layout(
            (VALUE_SIZE, HEAD_SIZE, vh_chunks),
            stride=(HEAD_SIZE, 1, VALUE_SIZE * HEAD_SIZE),
        )
        ws_gf_g_layout = cute.make_layout(
            (2, CHUNK_SIZE, vh_chunks),
            stride=(CHUNK_SIZE, 1, 2 * CHUNK_SIZE),
        )
        w_g = cute.make_tensor(ws_w.iterator, ws_key_g_layout)
        u0_g = cute.make_tensor(ws_u0.iterator, ws_key_g_layout)
        h_g = cute.make_tensor(ws_h.iterator, ws_h_g_layout)
        gf_g = cute.make_tensor(ws_g_factors.iterator, ws_gf_g_layout)

        q_heads = cute.size(k, mode=[1])
        token_extent = cute.size(k, mode=[0])
        if cutlass.const_expr(self.strided_inputs):
            k_g = cute.make_tensor(
                k.iterator,
                cute.make_layout((token_extent, HEAD_SIZE, q_heads), stride=(k.stride[0], 1, k.stride[1])),
            )
        else:
            k_g = cute.make_tensor(
                k.iterator,
                cute.make_layout((token_extent, HEAD_SIZE, q_heads), stride=(q_heads * HEAD_SIZE, 1, HEAD_SIZE)),
            )

        k_atom, k_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), k_g, cute.slice_(qk_layout, (None, None, 0)), (CHUNK_SIZE, HEAD_SIZE)
        )
        w_atom, w_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), w_g, cute.slice_(qk_layout, (None, None, 0)), (CHUNK_SIZE, HEAD_SIZE)
        )
        u0_atom, u0_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), u0_g, cute.slice_(u0_layout, (None, None, 0)), (CHUNK_SIZE, self.value_tile)
        )
        gf_atom, gf_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), gf_g, cute.slice_(gf_smem_layout, (None, None, 0)), (2, CHUNK_SIZE)
        )
        h_out_atom, h_out_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            h_g,
            cute.slice_(h_out_layout, (None, None, 0)),
            (self.value_tile, HEAD_SIZE),
        )
        u_out_atom, u_out_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            u0_g,
            cute.slice_(u_out_layout, (None, None, 0)),
            (CHUNK_SIZE, self.value_tile),
        )

        # Output reads the same H and overwritten U_0 through full-width G2S descriptors.
        qh_op = warpgroup.MmaF16BF16Op(
            cutlass.BFloat16,
            cutlass.Float32,
            (CHUNK_SIZE, VALUE_SIZE, _WGMMA_K),
            warpgroup.OperandSource.SMEM,
            OperandMajorMode.K,
            OperandMajorMode.K,
        )
        au_op = warpgroup.MmaF16BF16Op(
            cutlass.BFloat16,
            cutlass.Float32,
            (CHUNK_SIZE, VALUE_SIZE, _WGMMA_K),
            warpgroup.OperandSource.SMEM,
            OperandMajorMode.K,
            OperandMajorMode.MN,
        )
        qh_mma = cute.make_tiled_mma(cute.make_mma_atom(qh_op), cute.make_layout((1, 1, 1)))
        au_mma = cute.make_tiled_mma(cute.make_mma_atom(au_op), cute.make_layout((1, 1, 1)))

        q_layout = cute.tile_to_shape(op_atom, (CHUNK_SIZE, HEAD_SIZE, _K3_Q_STAGES), (0, 1, 2))
        h_layout = cute.tile_to_shape(op_atom, (VALUE_SIZE, HEAD_SIZE, self.hug_stages), (0, 1, 2))
        u_layout = cute.tile_to_shape(op_atom, (CHUNK_SIZE, VALUE_SIZE, self.hug_stages), (0, 1, 2))
        aqk_layout = cute.tile_to_shape(op_atom, (CHUNK_SIZE, CHUNK_SIZE, self.a_stages), (0, 1, 2))
        out_layout = cute.tile_to_shape(op_atom, (CHUNK_SIZE, VALUE_SIZE, _K3_OUT_STAGES), (0, 1, 2))
        gf_layout = cute.make_layout((2, CHUNK_SIZE, self.hug_stages), stride=(CHUNK_SIZE, 1, 2 * CHUNK_SIZE))

        v_heads = cute.size(output, mode=[1])
        token_extent = cute.size(q, mode=[0])
        if cutlass.const_expr(self.strided_inputs):
            q_g = cute.make_tensor(
                q.iterator,
                cute.make_layout((token_extent, HEAD_SIZE, q_heads), stride=(q.stride[0], 1, q.stride[1])),
            )
        else:
            q_g = cute.make_tensor(
                q.iterator,
                cute.make_layout((token_extent, HEAD_SIZE, q_heads), stride=(q_heads * HEAD_SIZE, 1, HEAD_SIZE)),
            )
        out_g = cute.make_tensor(
            output.iterator,
            cute.make_layout((token_extent, VALUE_SIZE, v_heads), stride=(v_heads * VALUE_SIZE, 1, VALUE_SIZE)),
        )

        aqk_g = cute.make_tensor(
            ws_aqk.iterator,
            cute.make_layout((CHUNK_SIZE, CHUNK_SIZE, vh_chunks), stride=(CHUNK_SIZE, 1, CHUNK_SIZE * CHUNK_SIZE)),
        )

        q_atom, q_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), q_g, cute.slice_(q_layout, (None, None, 0)), (CHUNK_SIZE, HEAD_SIZE)
        )
        h_atom, h_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), h_g, cute.slice_(h_layout, (None, None, 0)), (VALUE_SIZE, HEAD_SIZE)
        )
        u_atom, u_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), u0_g, cute.slice_(u_layout, (None, None, 0)), (CHUNK_SIZE, VALUE_SIZE)
        )
        aqk_atom, aqk_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), aqk_g, cute.slice_(aqk_layout, (None, None, 0)), (CHUNK_SIZE, CHUNK_SIZE)
        )
        out_atom, out_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), out_g, cute.slice_(out_layout, (None, None, 0)), (CHUNK_SIZE, VALUE_SIZE)
        )

        # Both phases reuse the BF16 arena and the FP32 factors. Mbarriers never alias.
        state_arena_elems = (
            2 * cute.cosize(qk_layout) + cute.cosize(u0_layout) + cute.cosize(h_out_layout) + cute.cosize(u_out_layout)
        )
        output_arena_elems = (
            cute.cosize(q_layout)
            + cute.cosize(h_layout)
            + cute.cosize(u_layout)
            + cute.cosize(aqk_layout)
            + cute.cosize(out_layout)
        )
        arena_elems = max(state_arena_elems, output_arena_elems)
        gf_elems = max(cute.cosize(gf_smem_layout), cute.cosize(gf_layout))

        @cute.struct
        class SharedStorage:
            arena: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, arena_elems], 1024]
            gf_buf: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, gf_elems], 128]
            in_barriers: cute.struct.MemRange[cutlass.Int64, 2 * self.in_stages]
            state_out_barriers: cute.struct.MemRange[cutlass.Int64, 2 * self.out_stages]
            q_barriers: cute.struct.MemRange[cutlass.Int64, 2 * _K3_Q_STAGES]
            hu_barriers: cute.struct.MemRange[cutlass.Int64, 2 * self.hug_stages]
            a_barriers: cute.struct.MemRange[cutlass.Int64, 2 * self.a_stages]
            out_barriers: cute.struct.MemRange[cutlass.Int64, 2 * _K3_OUT_STAGES]
            fifo_barriers: cute.struct.MemRange[cutlass.Int64, 8]
            tickets: cute.struct.MemRange[cutlass.Int32, 4]
            role: cute.struct.MemRange[cutlass.Int32, 2]

        self.shared_storage = SharedStorage
        self.kernel(
            k_atom,
            k_tma,
            w_atom,
            w_tma,
            u0_atom,
            u0_tma,
            gf_atom,
            gf_tma,
            h_out_atom,
            h_out_tma,
            u_out_atom,
            u_out_tma,
            cu_seqlens,
            seq_chunk_offsets,
            initial_state_indices,
            final_state_indices,
            initial_state,
            final_state,
            num_sequences,
            num_q_heads,
            num_v_heads,
            total_tokens,
            state_mma,
            tok64_mma,
            qk_layout,
            u0_layout,
            h_out_layout,
            u_out_layout,
            gf_smem_layout,
            q_atom,
            q_tma,
            h_atom,
            h_tma,
            u_atom,
            u_tma,
            aqk_atom,
            aqk_tma,
            out_atom,
            out_tma,
            chunk_starts,
            chunk_valid_lens,
            output,
            scale,
            qh_mma,
            au_mma,
            q_layout,
            h_layout,
            u_layout,
            aqk_layout,
            out_layout,
            gf_layout,
            control,
            total_chunks,
        ).launch(
            grid=(sm_count, 1, 1),
            block=(self.threads_per_cta, 1, 1),
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
        )

    @cute.jit
    def _arena_view(self, raw: cute.Pointer, layout: cute.ComposedLayout) -> cute.Tensor:
        return cute.make_tensor(
            cute.recast_ptr(raw, swizzle_=layout.inner, dtype=cutlass.BFloat16),
            layout.outer,
        )

    @cute.jit
    def _run_state(
        self,
        is_io: cutlass.Boolean,
        storage,
        p: cute.Pointer,
        work_index: cutlass.Int32,
        k_atom: cute.CopyAtom,
        k_tma: cute.Tensor,
        w_atom: cute.CopyAtom,
        w_tma: cute.Tensor,
        u0_atom: cute.CopyAtom,
        u0_tma: cute.Tensor,
        gf_atom: cute.CopyAtom,
        gf_tma: cute.Tensor,
        h_out_atom: cute.CopyAtom,
        h_out_tma: cute.Tensor,
        u_out_atom: cute.CopyAtom,
        u_out_tma: cute.Tensor,
        cu_seqlens: cute.Tensor,
        seq_chunk_offsets: cute.Tensor,
        initial_state_indices: cute.Tensor,
        final_state_indices: cute.Tensor,
        initial_state: cute.Tensor,
        final_state: cute.Tensor,
        num_sequences: cutlass.Int32,
        num_q_heads: cutlass.Int32,
        num_v_heads: cutlass.Int32,
        total_tokens: cutlass.Int32,
        scale: cutlass.Float32,
        state_mma: cute.TiledMma,
        tok64_mma: cute.TiledMma,
        qk_layout: cute.ComposedLayout,
        u0_layout: cute.ComposedLayout,
        h_out_layout: cute.ComposedLayout,
        u_out_layout: cute.ComposedLayout,
        gf_smem_layout: cute.Layout,
    ) -> None:
        thread, _, _ = cute.arch.thread_idx()
        wg = cute.arch.make_warp_uniform(thread // _WARP_GROUP_SIZE)
        tid = thread - wg * _WARP_GROUP_SIZE
        warp_idx = cute.arch.make_warp_uniform(tid // 32)
        lane_idx = tid % cutlass.Int32(32)

        value_tiles = cutlass.Int32(VALUE_SIZE // self.value_tile)
        per_seq_work = num_v_heads * value_tiles
        raw_seq = work_index // per_seq_work
        rem = work_index - raw_seq * per_seq_work
        v_head = rem // value_tiles
        v_tile_idx = rem - v_head * value_tiles
        v_start = v_tile_idx * cutlass.Int32(self.value_tile)
        group_size = num_v_heads // num_q_heads
        q_head = v_head // group_size

        seq = raw_seq
        seq_start = cutlass.Int32(0)
        seq_end = total_tokens
        chunk_base = cutlass.Int32(0)
        if cutlass.const_expr(not self.single_sequence):
            if cutlass.const_expr(self.length_ranked_sequence_order):
                seq = _precomputed_lpt32_sequence(seq_chunk_offsets, raw_seq, num_sequences)
            seq_start = cutlass.Int32(cu_seqlens[seq])
            seq_end = cutlass.Int32(cu_seqlens[seq + cutlass.Int32(1)])
            chunk_base = cutlass.Int32(seq_chunk_offsets[seq])
        seq_len = seq_end - seq_start
        seq_chunks = (seq_len + cutlass.Int32(CHUNK_SIZE - 1)) // cutlass.Int32(CHUNK_SIZE)

        raw = storage.arena.data_ptr()
        k_ptr = raw + cute.cosize(qk_layout)
        u0_ptr = k_ptr + cute.cosize(qk_layout)
        h_ptr = u0_ptr + cute.cosize(u0_layout)
        u_ptr = h_ptr + cute.cosize(h_out_layout)
        s_w = self._arena_view(raw, qk_layout)
        s_k_sd = self._arena_view(k_ptr, qk_layout)
        s_k_ds = self._arena_view(k_ptr, cute.select(qk_layout, [1, 0, 2]))
        s_u0 = self._arena_view(u0_ptr, u0_layout)
        s_u0_vt = self._arena_view(u0_ptr, cute.select(u0_layout, [1, 0, 2]))
        s_h_out = self._arena_view(h_ptr, h_out_layout)
        s_u_out = self._arena_view(u_ptr, u_out_layout)
        s_u_out_vt = self._arena_view(u_ptr, cute.select(u_out_layout, [1, 0, 2]))
        s_gf = storage.gf_buf.get_tensor(gf_smem_layout)

        tx_bytes = 2 * CHUNK_SIZE * HEAD_SIZE * 2 + CHUNK_SIZE * self.value_tile * 2 + 2 * CHUNK_SIZE * 4
        num_state_wgs = 1 if self.single_state_owner else 2
        in_pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.in_barriers.data_ptr(),
            num_stages=self.in_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, num_state_wgs * (_WARP_GROUP_SIZE // 32)),
            tx_count=tx_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        out_pipe = pipeline.PipelineAsync.create(
            barrier_storage=storage.state_out_barriers.data_ptr(),
            num_stages=self.out_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, num_state_wgs * _WARP_GROUP_SIZE),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32),
        )
        cute.arch.sync_threads()

        if is_io:
            if warp_idx == cutlass.Int32(0):
                in_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.in_stages)
                w_smem, w_gmem = cpasync.tma_partition(
                    w_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(s_w, 0, 2),
                    cute.group_modes(cute.local_tile(w_tma, (CHUNK_SIZE, HEAD_SIZE), (0, 0, None)), 0, 2),
                )
                gf_smem, gf_gmem = cpasync.tma_partition(
                    gf_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(s_gf, 0, 2),
                    cute.group_modes(cute.local_tile(gf_tma, (2, CHUNK_SIZE), (0, 0, None)), 0, 2),
                )
                u0_base_view = cute.domain_offset((cutlass.Int32(0), v_start, cutlass.Int32(0)), u0_tma)

                for step in cutlass.range(seq_chunks, unroll=1):
                    g_chunk = chunk_base + step
                    vh_idx = g_chunk * num_v_heads + v_head
                    c_start = seq_start + step * cutlass.Int32(CHUNK_SIZE)
                    k_view = cute.domain_offset((c_start, cutlass.Int32(0), cutlass.Int32(0)), k_tma)
                    k_tile = cute.zipped_divide(k_view[None, None, q_head], (CHUNK_SIZE, HEAD_SIZE))[
                        ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
                    ]
                    u0_tile = cute.zipped_divide(u0_base_view[None, None, vh_idx], (CHUNK_SIZE, self.value_tile))[
                        ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
                    ]
                    st = in_prod.index
                    k_s, k_g_p = cpasync.tma_partition(
                        k_atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(s_k_sd[None, None, st], 0, 2),
                        cute.group_modes(k_tile, 0, 2),
                    )
                    u0_s, u0_g_p = cpasync.tma_partition(
                        u0_atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(s_u0[None, None, st], 0, 2),
                        cute.group_modes(u0_tile, 0, 2),
                    )
                    in_pipe.producer_acquire(in_prod)
                    bar = in_pipe.producer_get_barrier(in_prod)
                    cute.copy(k_atom, k_g_p, k_s, tma_bar_ptr=bar)
                    cute.copy(w_atom, w_gmem[(None, vh_idx)], w_smem[(None, st)], tma_bar_ptr=bar)
                    cute.copy(u0_atom, u0_g_p, u0_s, tma_bar_ptr=bar)
                    cute.copy(gf_atom, gf_gmem[(None, vh_idx)], gf_smem[(None, st)], tma_bar_ptr=bar)
                    in_pipe.producer_commit(in_prod)
                    in_prod.advance()

            elif warp_idx == cutlass.Int32(1):
                ready_ptr = p + 3 + (seq * num_v_heads + v_head) * value_tiles + v_tile_idx
                out_wait = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.out_stages)
                out_rel = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.out_stages)
                h_base_view = cute.domain_offset((v_start, cutlass.Int32(0), cutlass.Int32(0)), h_out_tma)
                u_base_view = cute.domain_offset((cutlass.Int32(0), v_start, cutlass.Int32(0)), u_out_tma)

                for lc in cutlass.range(seq_chunks, unroll=1):
                    g_chunk = chunk_base + lc
                    vh_idx = g_chunk * num_v_heads + v_head
                    out_pipe.consumer_wait(out_wait)

                    h_tile = cute.zipped_divide(h_base_view[None, None, vh_idx], (self.value_tile, HEAD_SIZE))[
                        ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
                    ]
                    u_tile = cute.zipped_divide(u_base_view[None, None, vh_idx], (CHUNK_SIZE, self.value_tile))[
                        ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
                    ]
                    h_smem, h_gmem = cpasync.tma_partition(
                        h_out_atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(s_h_out[None, None, out_wait.index], 0, 2),
                        cute.group_modes(h_tile, 0, 2),
                    )
                    u_smem, u_gmem = cpasync.tma_partition(
                        u_out_atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(s_u_out[None, None, out_wait.index], 0, 2),
                        cute.group_modes(u_tile, 0, 2),
                    )
                    cute.arch.fence_view_async_shared()
                    cute.copy(h_out_atom, h_smem, h_gmem)
                    cute.copy(u_out_atom, u_smem, u_gmem)
                    cute.arch.cp_async_bulk_commit_group()

                    # Only publish a prefix after all its H/U destination writes complete.
                    completed = lc + cutlass.Int32(1)
                    is_last = completed == seq_chunks
                    publish_now = (completed & cutlass.Int32(3)) == cutlass.Int32(0) or is_last
                    if cutlass.const_expr(self.out_stages == 1):
                        if publish_now:
                            cute.arch.cp_async_bulk_wait_group(0, read=False)
                            cute.arch.sync_warp()
                            if lane_idx == cutlass.Int32(0):
                                _release(ready_ptr, completed)
                            cute.arch.sync_warp()
                        else:
                            cute.arch.cp_async_bulk_wait_group(0, read=True)
                            cute.arch.sync_warp()
                        out_pipe.consumer_release(out_rel)
                        out_rel.advance()
                    else:
                        # Source completion suffices to recycle the previous SMEM stage.
                        if lc > cutlass.Int32(0):
                            cute.arch.cp_async_bulk_wait_group(1, read=True)
                            cute.arch.sync_warp()
                            out_pipe.consumer_release(out_rel)
                            out_rel.advance()

                        if publish_now:
                            cute.arch.cp_async_bulk_wait_group(0, read=False)
                            cute.arch.sync_warp()
                            if lane_idx == cutlass.Int32(0):
                                _release(ready_ptr, completed)
                            cute.arch.sync_warp()

                        if is_last:
                            out_pipe.consumer_release(out_rel)
                            out_rel.advance()
                    out_wait.advance()
        else:
            state_slab = wg - cutlass.Int32(1)
            shared_v_start = state_slab * cutlass.Int32(self.state_value_tile)
            state_v_start = v_start + shared_v_start

            state_thr = state_mma.get_slice(tid)
            tok64_thr = tok64_mma.get_slice(tid)
            token_coords = tok64_thr.partition_C(cute.make_identity_tensor((self.state_value_tile, CHUNK_SIZE)))
            state_acc = state_thr.make_fragment_C(state_thr.partition_shape_C((self.state_value_tile, HEAD_SIZE)))

            u0_s2r_atom = cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4),
                cutlass.BFloat16,
            )
            u0_s2r_copy = cute.make_tiled_copy_C(u0_s2r_atom, tok64_mma)
            u0_copy_thr = u0_s2r_copy.get_slice(tid)
            s_u0_wg_vt = cute.local_tile(s_u0_vt, (self.state_value_tile, CHUNK_SIZE), (state_slab, 0, None))

            h_r2s_atom = cute.make_copy_atom(
                warp.StMatrix8x8x16bOp(transpose=False, num_matrices=4),
                cutlass.BFloat16,
            )
            h_r2s_copy = cute.make_tiled_copy_C(h_r2s_atom, state_mma)
            h_copy_thr = h_r2s_copy.get_slice(tid)
            s_h_wg = cute.local_tile(s_h_out, (self.state_value_tile, HEAD_SIZE), (state_slab, 0, None))

            u_r2s_atom = cute.make_copy_atom(
                warp.StMatrix8x8x16bOp(transpose=True, num_matrices=4),
                cutlass.BFloat16,
            )
            u_r2s_copy = cute.make_tiled_copy_C(u_r2s_atom, tok64_mma)
            u_copy_thr = u_r2s_copy.get_slice(tid)
            s_u_wg_vt = cute.local_tile(s_u_out_vt, (self.state_value_tile, CHUNK_SIZE), (state_slab, 0, None))

            if cutlass.const_expr(self.has_initial_state):
                init_slot = seq
                has_valid_init = cutlass.Boolean(True)
                if cutlass.const_expr(self.use_initial_state_indices):
                    init_slot = cutlass.Int32(initial_state_indices[seq])
                    has_valid_init = init_slot >= cutlass.Int32(0)
                if has_valid_init:
                    init_coords = state_thr.partition_C(cute.make_identity_tensor((self.state_value_tile, HEAD_SIZE)))
                    _load_state_cs_f32x2(state_acc, init_coords, initial_state, init_slot, v_head, state_v_start)
                else:
                    state_acc.fill(0.0)
            else:
                state_acc.fill(0.0)

            in_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.in_stages)
            out_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.out_stages)

            for lc in cutlass.range(seq_chunks, unroll=1):
                c_start = seq_start + lc * cutlass.Int32(CHUNK_SIZE)
                valid_t = cutlass.Int32(CHUNK_SIZE)
                if lc + cutlass.Int32(1) == seq_chunks:
                    valid_t = seq_end - c_start

                ready = in_pipe.consumer_try_wait(in_cons)
                # The previous update has retired, so packing S needs no input from this stage.
                state_a = _make_acc_into_op(state_acc, tok64_mma)
                _fence_register_fragment(state_a)
                in_pipe.consumer_wait(in_cons, ready)
                st = in_cons.index

                sw_acc = tok64_thr.make_fragment_C(tok64_thr.partition_shape_C((self.state_value_tile, CHUNK_SIZE)))
                w_b = tok64_thr.make_fragment_B(tok64_thr.partition_B(s_w[None, None, st]))
                warpgroup.fence()
                _wgmma_gemm(tok64_mma, sw_acc, state_a, w_b, False)
                warpgroup.commit_group()

                # Retiling describes SW's layout only. Load U_0 and decay S before acquiring
                # out_pipe so a single output stage drains behind SW work without stalling.
                u0_src_raw = u0_copy_thr.partition_S(s_u0_wg_vt[(None, None, st)])
                u0_src = cute.make_tensor(u0_src_raw.iterator.align(16), u0_src_raw.layout)
                sw_retiled = u0_copy_thr.retile(sw_acc)
                u0_frag = cute.make_fragment_like(sw_retiled, cutlass.BFloat16)
                cute.copy(u0_s2r_copy, u0_src, u0_frag)

                chunk_decay = s_gf[cutlass.Int32(0), valid_t - cutlass.Int32(1), st]
                if cutlass.const_expr(self.fold_scale):
                    chunk_decay = chunk_decay * scale
                for dec_i in cutlass.range(cute.size(state_acc), unroll_full=True):
                    state_acc[dec_i] = state_acc[dec_i] * chunk_decay

                # Publish the pre-decay state while SW is in flight.
                out_pipe.producer_acquire(out_prod)
                state_a_as_acc = cute.make_tensor(state_a.iterator, state_acc.layout)
                h_pub = h_copy_thr.retile(state_a_as_acc)
                h_dst_raw = h_copy_thr.partition_D(s_h_wg[(None, None, out_prod.index)])
                h_dst = cute.make_tensor(h_dst_raw.iterator.align(16), h_dst_raw.layout)
                cute.copy(h_r2s_copy, h_pub, h_dst)

                warpgroup.wait_group(0)
                sw_retiled.store(u0_frag.load().to(cutlass.Float32) - sw_retiled.load())

                u_src = u_copy_thr.retile(sw_acc)
                u_pub = cute.make_fragment_like(u_src, cutlass.BFloat16)

                # Scale U by tail decay and launch S += U_dec @ K FIRST, then overlap StMatrix(s_u_out).
                if valid_t < cutlass.Int32(CHUNK_SIZE):
                    for base in cutlass.range_constexpr(0, cute.size(sw_acc), 4):
                        _, ti0 = token_coords[base]
                        _, ti1 = token_coords[base + 1]
                        if ti0 >= valid_t:
                            sw_acc[base] = cutlass.Float32(0.0)
                            sw_acc[base + 2] = cutlass.Float32(0.0)
                        if ti1 >= valid_t:
                            sw_acc[base + 1] = cutlass.Float32(0.0)
                            sw_acc[base + 3] = cutlass.Float32(0.0)
                u_pub.store(u_src.load().to(cutlass.BFloat16))
                for base in cutlass.range_constexpr(0, cute.size(sw_acc), 4):
                    _, ti0 = token_coords[base]
                    td0, td1 = _load_gf_pair(s_gf, 1, ti0, st)
                    sw_acc[base] = sw_acc[base] * td0
                    sw_acc[base + 1] = sw_acc[base + 1] * td1
                    sw_acc[base + 2] = sw_acc[base + 2] * td0
                    sw_acc[base + 3] = sw_acc[base + 3] * td1

                val_dec_a = _make_acc_into_op(sw_acc, state_mma)
                k_ds_op = state_thr.make_fragment_B(state_thr.partition_B(s_k_ds[None, None, st]))
                _fence_register_fragment(val_dec_a)
                _fence_register_fragment(state_acc)
                warpgroup.fence()
                _wgmma_gemm(state_mma, state_acc, val_dec_a, k_ds_op, True)
                warpgroup.commit_group()

                u_dst_raw = u_copy_thr.partition_D(s_u_wg_vt[(None, None, out_prod.index)])
                u_dst = cute.make_tensor(u_dst_raw.iterator.align(16), u_dst_raw.layout)
                cute.copy(u_r2s_copy, u_pub, u_dst)
                cute.arch.fence_proxy("async.shared", space="cta")
                out_pipe.producer_commit(out_prod)
                out_prod.advance()

                warpgroup.wait_group(0)

                in_pipe.consumer_release(in_cons)
                in_cons.advance()

            if cutlass.const_expr(self.store_final_state):
                final_slot = seq
                should_store = cutlass.Boolean(True)
                if cutlass.const_expr(self.use_final_state_indices):
                    final_slot = cutlass.Int32(final_state_indices[seq])
                    should_store = final_slot >= cutlass.Int32(0)
                if should_store:
                    final_coords = state_thr.partition_C(cute.make_identity_tensor((self.state_value_tile, HEAD_SIZE)))
                    _store_state_cs_f32x2(state_acc, final_coords, final_state, final_slot, v_head, state_v_start)

    @cute.kernel
    def kernel(
        self,
        k_atom: cute.CopyAtom,
        k_tma: cute.Tensor,
        w_atom: cute.CopyAtom,
        w_tma: cute.Tensor,
        u0_atom: cute.CopyAtom,
        u0_tma: cute.Tensor,
        gf_atom: cute.CopyAtom,
        gf_tma: cute.Tensor,
        h_out_atom: cute.CopyAtom,
        h_out_tma: cute.Tensor,
        u_out_atom: cute.CopyAtom,
        u_out_tma: cute.Tensor,
        cu_seqlens: cute.Tensor,
        seq_chunk_offsets: cute.Tensor,
        initial_state_indices: cute.Tensor,
        final_state_indices: cute.Tensor,
        initial_state: cute.Tensor,
        final_state: cute.Tensor,
        num_sequences: cutlass.Int32,
        num_q_heads: cutlass.Int32,
        num_v_heads: cutlass.Int32,
        total_tokens: cutlass.Int32,
        state_mma: cute.TiledMma,
        tok64_mma: cute.TiledMma,
        qk_layout: cute.ComposedLayout,
        u0_layout: cute.ComposedLayout,
        h_out_layout: cute.ComposedLayout,
        u_out_layout: cute.ComposedLayout,
        gf_smem_layout: cute.Layout,
        q_atom: cute.CopyAtom,
        q_tma: cute.Tensor,
        h_atom: cute.CopyAtom,
        h_tma: cute.Tensor,
        u_atom: cute.CopyAtom,
        u_tma: cute.Tensor,
        aqk_atom: cute.CopyAtom,
        aqk_tma: cute.Tensor,
        out_atom: cute.CopyAtom,
        out_tma: cute.Tensor,
        chunk_starts: cute.Tensor,
        chunk_valid_lens: cute.Tensor,
        output: cute.Tensor,
        scale: cutlass.Float32,
        qh_mma: cute.TiledMma,
        au_mma: cute.TiledMma,
        q_layout: cute.ComposedLayout,
        h_layout: cute.ComposedLayout,
        u_layout: cute.ComposedLayout,
        aqk_layout: cute.ComposedLayout,
        out_layout: cute.ComposedLayout,
        gf_layout: cute.Layout,
        control: cute.Tensor,
        total_chunks: cutlass.Int32,
    ) -> None:
        thread, _, _ = cute.arch.thread_idx()
        wg = cute.arch.make_warp_uniform(thread // _WARP_GROUP_SIZE)
        tid = thread - wg * _WARP_GROUP_SIZE

        allocator = _SMEM_ALLOCATOR()
        storage = allocator.allocate(self.shared_storage)
        role = storage.role.get_tensor(cute.make_layout((2,), stride=(1,)))
        # control = [state_claimed, state_done, next_ticket, ready...]
        p = control.iterator
        num_owners = num_sequences * num_v_heads * cutlass.Int32(VALUE_SIZE // self.value_tile)
        if thread == cutlass.Int32(0):
            role[0] = _inc(p)
            role[1] = cutlass.Int32(0)
        cute.arch.sync_threads()
        work_index = cute.arch.make_warp_uniform(role[0])

        if wg == cutlass.Int32(0):
            cute.arch.setmaxregister_decrease(_K2_PRODUCER_REGS_V64 if self.single_state_owner else _K2_PRODUCER_REGS_V128)
        else:
            cute.arch.setmaxregister_increase(_K2_STATE_REGS_V64 if self.single_state_owner else _K2_STATE_REGS_V128)

        if work_index < num_owners:
            self._run_state(
                wg == cutlass.Int32(0),
                storage,
                p,
                work_index,
                k_atom,
                k_tma,
                w_atom,
                w_tma,
                u0_atom,
                u0_tma,
                gf_atom,
                gf_tma,
                h_out_atom,
                h_out_tma,
                u_out_atom,
                u_out_tma,
                cu_seqlens,
                seq_chunk_offsets,
                initial_state_indices,
                final_state_indices,
                initial_state,
                final_state,
                num_sequences,
                num_q_heads,
                num_v_heads,
                total_tokens,
                scale,
                state_mma,
                tok64_mma,
                qk_layout,
                u0_layout,
                h_out_layout,
                u_out_layout,
                gf_smem_layout,
            )
            # All WGMMA, final-state writes and full H/U store waits precede completion.
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_threads()
            if thread == cutlass.Int32(0):
                old = _inc_done(p + 1)
                if old == num_owners - cutlass.Int32(1):
                    role[1] = cutlass.Int32(1)
        cute.arch.sync_threads()
        self._run_output(
            wg == cutlass.Int32(0),
            storage,
            p,
            role,
            num_owners,
            wg,
            tid,
            gf_atom,
            gf_tma,
            seq_chunk_offsets,
            num_sequences,
            num_q_heads,
            num_v_heads,
            total_tokens,
            q_atom,
            q_tma,
            h_atom,
            h_tma,
            u_atom,
            u_tma,
            aqk_atom,
            aqk_tma,
            out_atom,
            out_tma,
            chunk_starts,
            chunk_valid_lens,
            output,
            scale,
            qh_mma,
            au_mma,
            q_layout,
            h_layout,
            u_layout,
            aqk_layout,
            out_layout,
            gf_layout,
            total_chunks,
        )

    @cute.jit
    def _run_output(
        self,
        is_io: cutlass.Boolean,
        storage,
        p: cute.Pointer,
        role: cute.Tensor,
        num_owners: cutlass.Int32,
        wg: cutlass.Int32,
        tid: cutlass.Int32,
        gf_atom: cute.CopyAtom,
        gf_tma: cute.Tensor,
        seq_chunk_offsets: cute.Tensor,
        num_sequences: cutlass.Int32,
        num_q_heads: cutlass.Int32,
        num_v_heads: cutlass.Int32,
        total_tokens: cutlass.Int32,
        q_atom: cute.CopyAtom,
        q_tma: cute.Tensor,
        h_atom: cute.CopyAtom,
        h_tma: cute.Tensor,
        u_atom: cute.CopyAtom,
        u_tma: cute.Tensor,
        aqk_atom: cute.CopyAtom,
        aqk_tma: cute.Tensor,
        out_atom: cute.CopyAtom,
        out_tma: cute.Tensor,
        chunk_starts: cute.Tensor,
        chunk_valid_lens: cute.Tensor,
        output: cute.Tensor,
        scale: cutlass.Float32,
        qh_mma: cute.TiledMma,
        au_mma: cute.TiledMma,
        q_layout: cute.ComposedLayout,
        h_layout: cute.ComposedLayout,
        u_layout: cute.ComposedLayout,
        aqk_layout: cute.ComposedLayout,
        out_layout: cute.ComposedLayout,
        gf_layout: cute.Layout,
        total_chunks: cutlass.Int32,
    ) -> None:
        # Only now may Output reuse the State arena. Initialize all pipes before WG2 parks.
        warp_idx = cute.arch.make_warp_uniform(tid // 32)
        lane_idx = tid % cutlass.Int32(32)
        gva_ratio = cutlass.Int32(self.gva_ratio)
        raw = storage.arena.data_ptr()
        h_ptr = raw + cute.cosize(q_layout)
        u_ptr = h_ptr + cute.cosize(h_layout)
        aqk_ptr = u_ptr + cute.cosize(u_layout)
        o_ptr = aqk_ptr + cute.cosize(aqk_layout)
        s_q = self._arena_view(raw, q_layout)
        s_h = self._arena_view(h_ptr, h_layout)
        s_u = self._arena_view(u_ptr, u_layout)
        s_u_ds = self._arena_view(u_ptr, cute.select(u_layout, [1, 0, 2]))
        s_aqk = self._arena_view(aqk_ptr, aqk_layout)
        s_out = self._arena_view(o_ptr, out_layout)
        s_gf = storage.gf_buf.get_tensor(gf_layout)

        q_pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.q_barriers.data_ptr(),
            num_stages=_K3_Q_STAGES,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, _WARP_GROUP_SIZE // 32),
            tx_count=_K3_Q_TX_BYTES,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        hu_pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.hu_barriers.data_ptr(),
            num_stages=self.hug_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, _WARP_GROUP_SIZE // 32),
            tx_count=_K3_HU_TX_BYTES - self.a_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        a_pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.a_barriers.data_ptr(),
            num_stages=self.a_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, _WARP_GROUP_SIZE // 32),
            tx_count=self.a_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        out_pipe = pipeline.PipelineAsync.create(
            barrier_storage=storage.out_barriers.data_ptr(),
            num_stages=_K3_OUT_STAGES,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, _WARP_GROUP_SIZE),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32),
        )
        tickets = storage.tickets.get_tensor(cute.make_layout((4,), stride=(1,)))
        fifo = pipeline.PipelineAsync.create(
            barrier_storage=storage.fifo_barriers.data_ptr(),
            num_stages=4,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 192),
        )
        cute.arch.sync_threads()

        if is_io:
            if warp_idx == cutlass.Int32(0):
                q_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, _K3_Q_STAGES)
                hu_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.hug_stages)
                a_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.a_stages)
                h_smem, h_gmem = cpasync.tma_partition(
                    h_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(s_h, 0, 2),
                    cute.group_modes(cute.local_tile(h_tma, (VALUE_SIZE, HEAD_SIZE), (0, 0, None)), 0, 2),
                )
                u_smem, u_gmem = cpasync.tma_partition(
                    u_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(s_u, 0, 2),
                    cute.group_modes(cute.local_tile(u_tma, (CHUNK_SIZE, VALUE_SIZE), (0, 0, None)), 0, 2),
                )
                aqk_smem, aqk_gmem = cpasync.tma_partition(
                    aqk_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(s_aqk, 0, 2),
                    cute.group_modes(cute.local_tile(aqk_tma, (CHUNK_SIZE, CHUNK_SIZE), (0, 0, None)), 0, 2),
                )
                gf_smem, gf_gmem = cpasync.tma_partition(
                    gf_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(s_gf, 0, 2),
                    cute.group_modes(cute.local_tile(gf_tma, (2, CHUNK_SIZE), (0, 0, None)), 0, 2),
                )

                drained_fenced = cutlass.Boolean(False)
                fifo_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 4)
                running = cutlass.Boolean(True)
                while running:
                    fifo.consumer_wait(fifo_cons)
                    q_tile_idx = tickets[fifo_cons.index]
                    fifo.consumer_release(fifo_cons)
                    fifo_cons.advance()
                    running = q_tile_idx >= cutlass.Int32(0)
                    if running:
                        if not drained_fenced:
                            done_flag = cutlass.Int32(0)
                            if lane_idx == cutlass.Int32(0):
                                if role[1] != cutlass.Int32(0) or _acquire(p + 1) >= num_owners:
                                    done_flag = cutlass.Int32(1)
                            done_flag = cute.arch.shuffle_sync(done_flag, 0)
                            cute.arch.sync_warp()
                            _fence_async_global()
                            if done_flag != cutlass.Int32(0):
                                drained_fenced = cutlass.Boolean(True)
                        chunk_idx = q_tile_idx // num_q_heads
                        q_head = q_tile_idx - chunk_idx * num_q_heads

                        chunk_start = cutlass.Int32(0)
                        valid_tokens = cutlass.Int32(0)
                        if cutlass.const_expr(self.single_sequence):
                            chunk_start = chunk_idx * cutlass.Int32(CHUNK_SIZE)
                            rem = total_tokens - chunk_start
                            valid_tokens = cutlass.Int32(CHUNK_SIZE)
                            if rem < valid_tokens:
                                valid_tokens = rem
                        else:
                            valid_tokens = cutlass.Int32(chunk_valid_lens[chunk_idx])
                            if valid_tokens > cutlass.Int32(0):
                                chunk_start = cutlass.Int32(chunk_starts[chunk_idx])

                        if valid_tokens > cutlass.Int32(0):
                            q_view = cute.domain_offset((chunk_start, cutlass.Int32(0), cutlass.Int32(0)), q_tma)
                            q_tile = cute.zipped_divide(q_view[None, None, q_head], (CHUNK_SIZE, HEAD_SIZE))[
                                ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
                            ]
                            q_s, q_g_p = cpasync.tma_partition(
                                q_atom,
                                0,
                                cute.make_layout(1),
                                cute.group_modes(s_q[None, None, q_prod.index], 0, 2),
                                cute.group_modes(q_tile, 0, 2),
                            )
                            q_pipe.producer_acquire(q_prod)
                            bar_q = q_pipe.producer_get_barrier(q_prod)
                            cute.copy(q_atom, q_g_p, q_s, tma_bar_ptr=bar_q)
                            q_pipe.producer_commit(q_prod)
                            q_prod.advance()

                            for r in cutlass.range(self.gva_ratio, unroll=1):
                                v_head = q_head * gva_ratio + r
                                vh_idx = chunk_idx * num_v_heads + v_head
                                hu_st = hu_prod.index
                                hu_pipe.producer_acquire(hu_prod)
                                bar_hu = hu_pipe.producer_get_barrier(hu_prod)
                                cute.copy(h_atom, h_gmem[(None, vh_idx)], h_smem[(None, hu_st)], tma_bar_ptr=bar_hu)
                                cute.copy(u_atom, u_gmem[(None, vh_idx)], u_smem[(None, hu_st)], tma_bar_ptr=bar_hu)
                                cute.copy(gf_atom, gf_gmem[(None, vh_idx)], gf_smem[(None, hu_st)], tma_bar_ptr=bar_hu)
                                hu_pipe.producer_commit(hu_prod)
                                hu_prod.advance()
                                a_pipe.producer_acquire(a_prod)
                                bar_a = a_pipe.producer_get_barrier(a_prod)
                                cute.copy(
                                    aqk_atom, aqk_gmem[(None, vh_idx)], aqk_smem[(None, a_prod.index)], tma_bar_ptr=bar_a
                                )
                                a_pipe.producer_commit(a_prod)
                                a_prod.advance()

            elif warp_idx == cutlass.Int32(1):
                out_wait = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, _K3_OUT_STAGES)
                out_rel = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, _K3_OUT_STAGES)
                store_pipe = pipeline.PipelineTmaStore.create(
                    num_stages=_K3_OUT_STAGES,
                    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                )
                tma_in_flight = cutlass.Int32(0)

                fifo_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 4)
                running = cutlass.Boolean(True)
                while running:
                    fifo.consumer_wait(fifo_cons)
                    q_tile_idx = tickets[fifo_cons.index]
                    fifo.consumer_release(fifo_cons)
                    fifo_cons.advance()
                    running = q_tile_idx >= cutlass.Int32(0)
                    if running:
                        chunk_idx = q_tile_idx // num_q_heads
                        q_head = q_tile_idx - chunk_idx * num_q_heads

                        chunk_start = cutlass.Int32(0)
                        valid_tokens = cutlass.Int32(0)
                        if cutlass.const_expr(self.single_sequence):
                            chunk_start = chunk_idx * cutlass.Int32(CHUNK_SIZE)
                            rem = total_tokens - chunk_start
                            valid_tokens = cutlass.Int32(CHUNK_SIZE)
                            if rem < valid_tokens:
                                valid_tokens = rem
                        else:
                            valid_tokens = cutlass.Int32(chunk_valid_lens[chunk_idx])
                            if valid_tokens > cutlass.Int32(0):
                                chunk_start = cutlass.Int32(chunk_starts[chunk_idx])

                        if valid_tokens > cutlass.Int32(0):
                            for r in cutlass.range(self.gva_ratio, unroll=1):
                                v_head = q_head * gva_ratio + r
                                out_pipe.consumer_wait(out_wait)
                                if valid_tokens == cutlass.Int32(CHUNK_SIZE):
                                    o_view = cute.domain_offset((chunk_start, cutlass.Int32(0), cutlass.Int32(0)), out_tma)
                                    o_tile = cute.zipped_divide(o_view[None, None, v_head], (CHUNK_SIZE, VALUE_SIZE))[
                                        ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
                                    ]
                                    o_smem, o_gmem = cpasync.tma_partition(
                                        out_atom,
                                        0,
                                        cute.make_layout(1),
                                        cute.group_modes(s_out[None, None, out_wait.index], 0, 2),
                                        cute.group_modes(o_tile, 0, 2),
                                    )
                                    cute.arch.fence_view_async_shared()
                                    cute.copy(out_atom, o_smem, o_gmem)
                                    store_pipe.producer_commit()
                                    if tma_in_flight > cutlass.Int32(0):
                                        store_pipe.producer_acquire()
                                        cute.arch.sync_warp()
                                        out_pipe.consumer_release(out_rel)
                                        out_rel.advance()
                                    else:
                                        tma_in_flight = cutlass.Int32(1)
                                else:
                                    if tma_in_flight > cutlass.Int32(0):
                                        store_pipe.producer_tail()
                                        cute.arch.sync_warp()
                                        out_pipe.consumer_release(out_rel)
                                        out_rel.advance()
                                        tma_in_flight = cutlass.Int32(0)
                                    _store_output_tail(
                                        s_out,
                                        output,
                                        out_wait.index,
                                        chunk_start,
                                        valid_tokens,
                                        v_head,
                                        cutlass.Int32(0),
                                        lane_idx,
                                        VALUE_SIZE,
                                    )
                                    cute.arch.sync_warp()
                                    out_pipe.consumer_release(out_rel)
                                    out_rel.advance()
                                out_wait.advance()

                if tma_in_flight > cutlass.Int32(0):
                    store_pipe.producer_tail()
                    cute.arch.sync_warp()
                    out_pipe.consumer_release(out_rel)
                    out_rel.advance()

            elif warp_idx == cutlass.Int32(2):
                last = role[1] != cutlass.Int32(0)
                actual_chunks = total_chunks
                if cutlass.const_expr(not self.single_sequence):
                    actual_chunks = cutlass.Int32(seq_chunk_offsets[num_sequences])
                limit = actual_chunks * num_q_heads
                fifo_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 4)
                scheduling = cutlass.Boolean(True)
                while scheduling:
                    fifo.producer_acquire(fifo_prod)
                    ticket = cutlass.Int32(-1)
                    if lane_idx == cutlass.Int32(0):
                        ticket = _claim_output(
                            p,
                            last,
                            num_owners,
                            limit,
                            num_q_heads,
                            num_sequences,
                            seq_chunk_offsets,
                            self.single_sequence,
                            self.ready_width,
                        )
                        tickets[fifo_prod.index] = ticket
                    ticket = cute.arch.shuffle_sync(ticket, 0)
                    cute.arch.sync_warp()
                    # Every scheduler publishes exactly one EOS, even with no valid tickets.
                    fifo.producer_commit(fifo_prod)
                    fifo_prod.advance()
                    scheduling = ticket >= cutlass.Int32(0)

        elif wg == cutlass.Int32(1):
            qh_thr = qh_mma.get_slice(tid)
            au_thr = au_mma.get_slice(tid)
            out_acc = qh_thr.make_fragment_C(qh_thr.partition_shape_C((CHUNK_SIZE, VALUE_SIZE)))
            out_coords = qh_thr.partition_C(cute.make_identity_tensor((CHUNK_SIZE, VALUE_SIZE)))

            out_r2s_atom = cute.make_copy_atom(
                warp.StMatrix8x8x16bOp(transpose=False, num_matrices=4),
                cutlass.BFloat16,
            )
            out_r2s_copy = cute.make_tiled_copy_C(out_r2s_atom, qh_mma)
            out_copy_thr = out_r2s_copy.get_slice(tid)
            out_src = out_copy_thr.retile(out_acc)
            out_pub = cute.make_fragment_like(out_src, cutlass.BFloat16)
            r0_out, _ = out_coords[0]
            r2_out, _ = out_coords[2]

            q_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, _K3_Q_STAGES)
            hu_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.hug_stages)
            a_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.a_stages)
            out_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, _K3_OUT_STAGES)
            # Keep the previous BF16 head live even across nonconsecutive FIFO tickets.
            has_pending_out = cutlass.Boolean(False)

            fifo_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 4)
            running = cutlass.Boolean(True)
            while running:
                fifo.consumer_wait(fifo_cons)
                q_tile_idx = tickets[fifo_cons.index]
                fifo.consumer_release(fifo_cons)
                fifo_cons.advance()
                running = q_tile_idx >= cutlass.Int32(0)
                if running:
                    chunk_idx = q_tile_idx // num_q_heads

                    valid_tokens = cutlass.Int32(0)
                    if cutlass.const_expr(self.single_sequence):
                        chunk_start = chunk_idx * cutlass.Int32(CHUNK_SIZE)
                        rem = total_tokens - chunk_start
                        valid_tokens = cutlass.Int32(CHUNK_SIZE)
                        if rem < valid_tokens:
                            valid_tokens = rem
                    else:
                        valid_tokens = cutlass.Int32(chunk_valid_lens[chunk_idx])

                    if valid_tokens > cutlass.Int32(0):
                        q_ready = q_pipe.consumer_try_wait(q_cons)
                        q_pipe.consumer_wait(q_cons, q_ready)
                        q_st = q_cons.index
                        q_op_a = qh_thr.make_fragment_A(qh_thr.partition_A(s_q[None, None, q_st]))

                        for r in cutlass.range(self.gva_ratio, unroll=1):
                            hu_ready = hu_pipe.consumer_try_wait(hu_cons)
                            hu_pipe.consumer_wait(hu_cons, hu_ready)
                            hu_st = hu_cons.index

                            h_op_b = qh_thr.make_fragment_B(qh_thr.partition_B(s_h[None, None, hu_st]))
                            aqk_op_a = au_thr.make_fragment_A(au_thr.partition_A(s_aqk[None, None, a_cons.index]))
                            u_op_b = au_thr.make_fragment_B(au_thr.partition_B(s_u_ds[None, None, hu_st]))

                            warpgroup.fence()
                            _wgmma_gemm(qh_mma, out_acc, q_op_a, h_op_b, False)
                            warpgroup.commit_group()

                            # Overlap previous head's StMatrix + out_pipe commit + current gs0/gs2 load with Q@H^T WGMMA!
                            if has_pending_out:
                                out_pipe.producer_acquire(out_prod)
                                out_dst_raw = out_copy_thr.partition_D(s_out[None, None, out_prod.index])
                                out_dst = cute.make_tensor(out_dst_raw.iterator.align(16), out_dst_raw.layout)
                                cute.copy(out_r2s_copy, out_pub, out_dst)
                                cute.arch.fence_proxy("async.shared", space="cta")
                                out_pipe.producer_commit(out_prod)
                                out_prod.advance()

                            if cutlass.const_expr(self.fold_scale):
                                gs0 = s_gf[cutlass.Int32(0), r0_out, hu_st]
                                gs2 = s_gf[cutlass.Int32(0), r2_out, hu_st]
                            else:
                                gs0 = s_gf[cutlass.Int32(0), r0_out, hu_st] * scale
                                gs2 = s_gf[cutlass.Int32(0), r2_out, hu_st] * scale
                            a_ready = a_pipe.consumer_try_wait(a_cons)
                            warpgroup.wait_group(0)

                            # Release Q immediately after the last head's Q@H^T retires so Warp 0 prefetches Q/H/U.
                            if r + cutlass.Int32(1) == gva_ratio:
                                q_pipe.consumer_release(q_cons)
                                q_cons.advance()

                            for base in cutlass.range_constexpr(0, cute.size(out_acc), 4):
                                out_acc[base] = out_acc[base] * gs0
                                out_acc[base + 1] = out_acc[base + 1] * gs0
                                out_acc[base + 2] = out_acc[base + 2] * gs2
                                out_acc[base + 3] = out_acc[base + 3] * gs2

                            a_pipe.consumer_wait(a_cons, a_ready)
                            _fence_register_fragment(out_acc)
                            warpgroup.fence()
                            _wgmma_gemm(au_mma, out_acc, aqk_op_a, u_op_b, True)
                            warpgroup.commit_group()
                            warpgroup.wait_group(0)

                            hu_pipe.consumer_release(hu_cons)
                            hu_cons.advance()
                            a_pipe.consumer_release(a_cons)
                            a_cons.advance()

                            out_pub.store(out_src.load().to(cutlass.BFloat16))
                            has_pending_out = cutlass.Boolean(True)

            # EOS has no following QH instruction to hide the last StMatrix.
            if has_pending_out:
                out_pipe.producer_acquire(out_prod)
                out_dst_raw = out_copy_thr.partition_D(s_out[None, None, out_prod.index])
                out_dst = cute.make_tensor(out_dst_raw.iterator.align(16), out_dst_raw.layout)
                cute.copy(out_r2s_copy, out_pub, out_dst)
                cute.arch.fence_proxy("async.shared", space="cta")
                out_pipe.producer_commit(out_prod)
                out_prod.advance()


class GDNCPPass1Kernel:
    """Single-launch fused Pass 1 kernel for intracard split-sequence CP.

    Co-schedules all Pass 1 roles on one CUDA stream in a single grid:
      - Role 0 (``split0_direct=True`` only): Split 0 V64 WY recurrence writing
        ``output[0 : c0 * 64]`` and ``states_p1[0]``.
      - Role 1 (P1A): State-only recurrence on splits ``1..P-2`` (when
        ``split0_direct=True``) or ``0..P-2`` (when ``split0_direct=False``),
        writing ``states_p1``.
      - Role 2 (P1B): ``transition_only`` recurrence on splits ``1..P-2`` with
        in-register identity initialization (zero HBM ``eye`` read), writing
        ``m_mid``.

    Every chunk executed in Pass 1 has ``valid_t == CHUNK_SIZE`` because the
    final partition (``P - 1``) owns the ragged tail and runs only in Pass 2.
    """

    def __init__(
        self,
        *,
        split0_direct: bool = False,
        mid_v64: bool = False,
        has_initial_state: bool = False,
        use_initial_state_indices: bool = False,
        strided_inputs: bool = False,
        fold_scale: bool = False,
    ) -> None:
        self.split0_direct = split0_direct
        self.mid_v64 = mid_v64
        self.has_initial_state = has_initial_state
        self.use_initial_state_indices = use_initial_state_indices
        self.strided_inputs = strided_inputs
        self.fold_scale = fold_scale
        self.state_value_tile = _STATE_VALUE_TILE
        self.mid_value_tile = 64 if mid_v64 else VALUE_SIZE
        self.mid_value_tiles = VALUE_SIZE // self.mid_value_tile
        self.threads_per_cta = (2 if mid_v64 else 3) * _WARP_GROUP_SIZE
        self.s0_in_stages = _K2_IN_STAGES_V64
        self.s0_out_stages = _K2_OUT_STAGES
        self.p1a_in_stages = _K2_STATE_IN_STAGES_NOOUT_V64 if mid_v64 else _K2_STATE_IN_STAGES_NOOUT_V128
        self.p1b_in_stages = _K2_STATE_IN_STAGES_NOOUT_V64

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        ws_aqk: cute.Tensor,
        ws_w: cute.Tensor,
        ws_u0: cute.Tensor,
        ws_g_factors: cute.Tensor,
        cu_p1: cute.Tensor,
        so_p1: cute.Tensor,
        initial_state_indices: cute.Tensor,
        initial_state: cute.Tensor,
        output: cute.Tensor,
        states_p1: cute.Tensor,
        m_mid: cute.Tensor,
        num_partitions: cutlass.Int32,
        num_q_heads: cutlass.Int32,
        num_v_heads: cutlass.Int32,
        total_tokens: cutlass.Int32,
        total_chunks: cutlass.Int32,
        scale: cutlass.Float32,
        stream: cuda.CUstream,
    ) -> None:
        state_op = warpgroup.MmaF16BF16Op(
            cutlass.BFloat16,
            cutlass.Float32,
            (self.state_value_tile, HEAD_SIZE, _WGMMA_K),
            warpgroup.OperandSource.RMEM,
            OperandMajorMode.K,
            OperandMajorMode.MN,
        )
        tok64_op = warpgroup.MmaF16BF16Op(
            cutlass.BFloat16,
            cutlass.Float32,
            (self.state_value_tile, CHUNK_SIZE, _WGMMA_K),
            warpgroup.OperandSource.RMEM,
            OperandMajorMode.K,
            OperandMajorMode.K,
        )
        state_mma = cute.make_tiled_mma(cute.make_mma_atom(state_op), cute.make_layout((1, 1, 1)))
        tok64_mma = cute.make_tiled_mma(cute.make_mma_atom(tok64_op), cute.make_layout((1, 1, 1)))

        op_atom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, cutlass.BFloat16)
        qk_s0_layout = cute.tile_to_shape(op_atom, (CHUNK_SIZE, HEAD_SIZE, self.s0_in_stages), (0, 1, 2))
        qk_p1a_layout = cute.tile_to_shape(op_atom, (CHUNK_SIZE, HEAD_SIZE, self.p1a_in_stages), (0, 1, 2))
        qk_p1b_layout = cute.tile_to_shape(op_atom, (CHUNK_SIZE, HEAD_SIZE, self.p1b_in_stages), (0, 1, 2))
        u0_s0_layout = cute.tile_to_shape(op_atom, (CHUNK_SIZE, self.state_value_tile, self.s0_in_stages), (0, 1, 2))
        u0_p1a_layout = cute.tile_to_shape(op_atom, (CHUNK_SIZE, self.mid_value_tile, self.p1a_in_stages), (0, 1, 2))
        tok_s0_layout = cute.tile_to_shape(op_atom, (CHUNK_SIZE, CHUNK_SIZE, self.s0_in_stages), (0, 1, 2))
        out_s0_layout = cute.tile_to_shape(op_atom, (CHUNK_SIZE, self.state_value_tile, self.s0_out_stages), (0, 1, 2))
        gf_s0_layout = cute.make_layout((2, CHUNK_SIZE, self.s0_in_stages), stride=(CHUNK_SIZE, 1, 2 * CHUNK_SIZE))
        gf_p1a_layout = cute.make_layout((2, CHUNK_SIZE, self.p1a_in_stages), stride=(CHUNK_SIZE, 1, 2 * CHUNK_SIZE))
        gf_p1b_layout = cute.make_layout((2, CHUNK_SIZE, self.p1b_in_stages), stride=(CHUNK_SIZE, 1, 2 * CHUNK_SIZE))

        vh_chunks = total_chunks * num_v_heads
        ws_key_g_layout = cute.make_layout(
            (CHUNK_SIZE, HEAD_SIZE, vh_chunks),
            stride=(HEAD_SIZE, 1, CHUNK_SIZE * HEAD_SIZE),
        )
        ws_gf_g_layout = cute.make_layout(
            (2, CHUNK_SIZE, vh_chunks),
            stride=(CHUNK_SIZE, 1, 2 * CHUNK_SIZE),
        )
        w_g = cute.make_tensor(ws_w.iterator, ws_key_g_layout)
        u0_g = cute.make_tensor(ws_u0.iterator, ws_key_g_layout)
        gf_g = cute.make_tensor(ws_g_factors.iterator, ws_gf_g_layout)

        q_heads = cute.size(k, mode=[1])
        token_extent = cute.size(k, mode=[0])
        if cutlass.const_expr(self.strided_inputs):
            k_g = cute.make_tensor(
                k.iterator,
                cute.make_layout((token_extent, HEAD_SIZE, q_heads), stride=(k.stride[0], 1, k.stride[1])),
            )
        else:
            k_g = cute.make_tensor(
                k.iterator,
                cute.make_layout((token_extent, HEAD_SIZE, q_heads), stride=(q_heads * HEAD_SIZE, 1, HEAD_SIZE)),
            )

        k_atom, k_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), k_g, cute.slice_(qk_p1b_layout, (None, None, 0)), (CHUNK_SIZE, HEAD_SIZE)
        )
        w_atom, w_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), w_g, cute.slice_(qk_p1b_layout, (None, None, 0)), (CHUNK_SIZE, HEAD_SIZE)
        )
        p1a_u0_atom, p1a_u0_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            u0_g,
            cute.slice_(u0_p1a_layout, (None, None, 0)),
            (CHUNK_SIZE, self.mid_value_tile),
        )
        gf_atom, gf_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), gf_g, cute.slice_(gf_p1b_layout, (None, None, 0)), (2, CHUNK_SIZE)
        )

        if cutlass.const_expr(self.split0_direct):
            ws_tok_g_layout = cute.make_layout(
                (CHUNK_SIZE, CHUNK_SIZE, vh_chunks),
                stride=(CHUNK_SIZE, 1, CHUNK_SIZE * CHUNK_SIZE),
            )
            aqk_g = cute.make_tensor(ws_aqk.iterator, ws_tok_g_layout)
            if cutlass.const_expr(self.strided_inputs):
                q_g = cute.make_tensor(
                    q.iterator,
                    cute.make_layout((token_extent, HEAD_SIZE, q_heads), stride=(q.stride[0], 1, q.stride[1])),
                )
            else:
                q_g = cute.make_tensor(
                    q.iterator,
                    cute.make_layout((token_extent, HEAD_SIZE, q_heads), stride=(q_heads * HEAD_SIZE, 1, HEAD_SIZE)),
                )
            v_heads = cute.size(output, mode=[1])
            out_g = cute.make_tensor(
                output.iterator,
                cute.make_layout((token_extent, VALUE_SIZE, v_heads), stride=(v_heads * VALUE_SIZE, 1, VALUE_SIZE)),
            )
            q_atom, q_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), q_g, cute.slice_(qk_s0_layout, (None, None, 0)), (CHUNK_SIZE, HEAD_SIZE)
            )
            aqk_atom, aqk_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                aqk_g,
                cute.slice_(tok_s0_layout, (None, None, 0)),
                (CHUNK_SIZE, CHUNK_SIZE),
            )
            s0_u0_atom, s0_u0_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                u0_g,
                cute.slice_(u0_s0_layout, (None, None, 0)),
                (CHUNK_SIZE, self.state_value_tile),
            )
            out_atom, out_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                out_g,
                cute.slice_(out_s0_layout, (None, None, 0)),
                (CHUNK_SIZE, self.state_value_tile),
            )
        else:
            q_atom, q_tma = None, None
            aqk_atom, aqk_tma = None, None
            s0_u0_atom, s0_u0_tma = None, None
            out_atom, out_tma = None, None

        # Union BF16 arena across mutually exclusive CTA roles (<= 212 KiB total):
        #   split0_direct: Role 0 = 208 KiB, Role 1 = 192/200 KiB, Role 2 = 160 KiB -> 208 KiB
        #   !split0_direct: Role 1 = 200/192 KiB, Role 2 = 160 KiB -> 200/192 KiB
        s0_arena_elems = (
            3 * cute.cosize(qk_s0_layout) + cute.cosize(u0_s0_layout) + cute.cosize(tok_s0_layout) + cute.cosize(out_s0_layout)
        )
        p1a_arena_elems = 2 * cute.cosize(qk_p1a_layout) + cute.cosize(u0_p1a_layout)
        p1b_arena_elems = 2 * cute.cosize(qk_p1b_layout)
        arena_elems = (
            max(s0_arena_elems, p1a_arena_elems, p1b_arena_elems)
            if self.split0_direct
            else max(p1a_arena_elems, p1b_arena_elems)
        )
        max_in_stages = max(self.s0_in_stages, self.p1a_in_stages, self.p1b_in_stages)
        gf_elems = 2 * CHUNK_SIZE * max_in_stages
        out_barrier_words = 2 * self.s0_out_stages if self.split0_direct else 1

        @cute.struct
        class SharedStorage:
            arena: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, arena_elems], 1024]
            gf_buf: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, gf_elems], 128]
            in_barriers: cute.struct.MemRange[cutlass.Int64, 2 * max_in_stages]
            out_barriers: cute.struct.MemRange[cutlass.Int64, out_barrier_words]

        n_mid = num_partitions - cutlass.Int32(2)
        mid_vtiles = cutlass.Int32(self.mid_value_tiles)
        grid_x = (num_partitions - cutlass.Int32(1) + n_mid) * num_v_heads * mid_vtiles
        if cutlass.const_expr(self.split0_direct):
            grid_x = (cutlass.Int32(2) + cutlass.Int32(2) * n_mid * mid_vtiles) * num_v_heads

        self.shared_storage = SharedStorage
        self.kernel(
            q_atom,
            q_tma,
            k_atom,
            k_tma,
            w_atom,
            w_tma,
            s0_u0_atom,
            s0_u0_tma,
            p1a_u0_atom,
            p1a_u0_tma,
            aqk_atom,
            aqk_tma,
            gf_atom,
            gf_tma,
            out_atom,
            out_tma,
            cu_p1,
            so_p1,
            initial_state_indices,
            initial_state,
            states_p1,
            m_mid,
            num_partitions,
            num_q_heads,
            num_v_heads,
            scale,
            state_mma,
            tok64_mma,
            qk_s0_layout,
            qk_p1a_layout,
            qk_p1b_layout,
            u0_s0_layout,
            u0_p1a_layout,
            tok_s0_layout,
            out_s0_layout,
            gf_s0_layout,
            gf_p1a_layout,
            gf_p1b_layout,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self.threads_per_cta, 1, 1),
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
        )

    @cute.jit
    def _arena_view(self, raw: cute.Pointer, layout: cute.ComposedLayout) -> cute.Tensor:
        return cute.make_tensor(
            cute.recast_ptr(raw, swizzle_=layout.inner, dtype=cutlass.BFloat16),
            layout.outer,
        )

    @cute.jit
    def _run_role_s0(
        self,
        cta_id: cutlass.Int32,
        wg: cutlass.Int32,
        tid: cutlass.Int32,
        storage,
        q_atom: cute.CopyAtom,
        q_tma: cute.Tensor,
        k_atom: cute.CopyAtom,
        k_tma: cute.Tensor,
        w_atom: cute.CopyAtom,
        w_tma: cute.Tensor,
        s0_u0_atom: cute.CopyAtom,
        s0_u0_tma: cute.Tensor,
        aqk_atom: cute.CopyAtom,
        aqk_tma: cute.Tensor,
        gf_atom: cute.CopyAtom,
        gf_tma: cute.Tensor,
        out_atom: cute.CopyAtom,
        out_tma: cute.Tensor,
        cu_p1: cute.Tensor,
        so_p1: cute.Tensor,
        initial_state_indices: cute.Tensor,
        initial_state: cute.Tensor,
        states_p1: cute.Tensor,
        num_q_heads: cutlass.Int32,
        num_v_heads: cutlass.Int32,
        scale: cutlass.Float32,
        state_mma: cute.TiledMma,
        tok64_mma: cute.TiledMma,
        qk_s0_layout: cute.ComposedLayout,
        u0_s0_layout: cute.ComposedLayout,
        tok_s0_layout: cute.ComposedLayout,
        out_s0_layout: cute.ComposedLayout,
        gf_s0_layout: cute.Layout,
    ) -> None:
        warp_idx = cute.arch.make_warp_uniform(tid // 32)
        v_head = cta_id >> cutlass.Int32(1)
        v_tile_idx = cta_id & cutlass.Int32(1)
        v_start = v_tile_idx * cutlass.Int32(self.state_value_tile)
        group_size = num_v_heads // num_q_heads
        q_head = v_head // group_size

        seq_start = cutlass.Int32(cu_p1[cutlass.Int32(0)])
        chunk_base = cutlass.Int32(so_p1[cutlass.Int32(0)])
        seq_chunks = cutlass.Int32(so_p1[cutlass.Int32(1)]) - chunk_base

        raw = storage.arena.data_ptr()
        k_ptr = raw + cute.cosize(qk_s0_layout)
        q_ptr = k_ptr + cute.cosize(qk_s0_layout)
        u0_ptr = q_ptr + cute.cosize(qk_s0_layout)
        aqk_ptr = u0_ptr + cute.cosize(u0_s0_layout)
        out_ptr = aqk_ptr + cute.cosize(tok_s0_layout)

        s_w = self._arena_view(raw, qk_s0_layout)
        s_k_sd = self._arena_view(k_ptr, qk_s0_layout)
        s_k_ds = self._arena_view(k_ptr, cute.select(qk_s0_layout, [1, 0, 2]))
        s_q = self._arena_view(q_ptr, qk_s0_layout)
        s_u0 = self._arena_view(u0_ptr, u0_s0_layout)
        s_u0_vt = self._arena_view(u0_ptr, cute.select(u0_s0_layout, [1, 0, 2]))
        s_aqk = self._arena_view(aqk_ptr, tok_s0_layout)
        s_out = self._arena_view(out_ptr, out_s0_layout)
        s_out_vt = self._arena_view(out_ptr, cute.select(out_s0_layout, [1, 0, 2]))
        s_gf = storage.gf_buf.get_tensor(gf_s0_layout)

        tx_bytes = (
            3 * CHUNK_SIZE * HEAD_SIZE * 2
            + CHUNK_SIZE * self.state_value_tile * 2
            + CHUNK_SIZE * CHUNK_SIZE * 2
            + 2 * CHUNK_SIZE * 4
        )
        # Initialize both pipes with all CTA threads before WG 2 exits (when 384 threads),
        # matching GDNStateOutputKernel._run_output because Pipeline*.create emits bar.sync 0.
        in_pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.in_barriers.data_ptr(),
            num_stages=self.s0_in_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, _WARP_GROUP_SIZE // 32),
            tx_count=tx_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        out_pipe = pipeline.PipelineAsync.create(
            barrier_storage=storage.out_barriers.data_ptr(),
            num_stages=self.s0_out_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, _WARP_GROUP_SIZE),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32),
        )
        cute.arch.sync_threads()

        if wg == cutlass.Int32(0):
            cute.arch.setmaxregister_decrease(_K2_PRODUCER_REGS_V64 if self.mid_v64 else _K2_PRODUCER_REGS_V128)
            if warp_idx == cutlass.Int32(0):
                in_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.s0_in_stages)
                w_smem, w_gmem = cpasync.tma_partition(
                    w_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(s_w, 0, 2),
                    cute.group_modes(cute.local_tile(w_tma, (CHUNK_SIZE, HEAD_SIZE), (0, 0, None)), 0, 2),
                )
                gf_smem, gf_gmem = cpasync.tma_partition(
                    gf_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(s_gf, 0, 2),
                    cute.group_modes(cute.local_tile(gf_tma, (2, CHUNK_SIZE), (0, 0, None)), 0, 2),
                )
                aqk_smem, aqk_gmem = cpasync.tma_partition(
                    aqk_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(s_aqk, 0, 2),
                    cute.group_modes(cute.local_tile(aqk_tma, (CHUNK_SIZE, CHUNK_SIZE), (0, 0, None)), 0, 2),
                )
                u0_base_view = cute.domain_offset((cutlass.Int32(0), v_start, cutlass.Int32(0)), s0_u0_tma)

                for step in cutlass.range(seq_chunks, unroll=1):
                    g_chunk = chunk_base + step
                    vh_idx = g_chunk * num_v_heads + v_head
                    c_start = seq_start + step * cutlass.Int32(CHUNK_SIZE)
                    k_view = cute.domain_offset((c_start, cutlass.Int32(0), cutlass.Int32(0)), k_tma)
                    k_tile = cute.zipped_divide(k_view[None, None, q_head], (CHUNK_SIZE, HEAD_SIZE))[
                        ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
                    ]
                    q_view = cute.domain_offset((c_start, cutlass.Int32(0), cutlass.Int32(0)), q_tma)
                    q_tile = cute.zipped_divide(q_view[None, None, q_head], (CHUNK_SIZE, HEAD_SIZE))[
                        ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
                    ]
                    u0_tile = cute.zipped_divide(u0_base_view[None, None, vh_idx], (CHUNK_SIZE, self.state_value_tile))[
                        ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
                    ]
                    st = in_prod.index
                    k_s, k_g_p = cpasync.tma_partition(
                        k_atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(s_k_sd[None, None, st], 0, 2),
                        cute.group_modes(k_tile, 0, 2),
                    )
                    q_s, q_g_p = cpasync.tma_partition(
                        q_atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(s_q[None, None, st], 0, 2),
                        cute.group_modes(q_tile, 0, 2),
                    )
                    u0_s, u0_g_p = cpasync.tma_partition(
                        s0_u0_atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(s_u0[None, None, st], 0, 2),
                        cute.group_modes(u0_tile, 0, 2),
                    )
                    in_pipe.producer_acquire(in_prod)
                    bar = in_pipe.producer_get_barrier(in_prod)
                    cute.copy(k_atom, k_g_p, k_s, tma_bar_ptr=bar)
                    cute.copy(w_atom, w_gmem[(None, vh_idx)], w_smem[(None, st)], tma_bar_ptr=bar)
                    cute.copy(gf_atom, gf_gmem[(None, vh_idx)], gf_smem[(None, st)], tma_bar_ptr=bar)
                    cute.copy(q_atom, q_g_p, q_s, tma_bar_ptr=bar)
                    cute.copy(s0_u0_atom, u0_g_p, u0_s, tma_bar_ptr=bar)
                    cute.copy(aqk_atom, aqk_gmem[(None, vh_idx)], aqk_smem[(None, st)], tma_bar_ptr=bar)
                    in_pipe.producer_commit(in_prod)
                    in_prod.advance()

            elif warp_idx == cutlass.Int32(1):
                out_wait = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.s0_out_stages)
                out_rel = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.s0_out_stages)
                store_pipe = pipeline.PipelineTmaStore.create(
                    num_stages=self.s0_out_stages,
                    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                )
                for lc in cutlass.range(seq_chunks, unroll=1):
                    c_start = seq_start + lc * cutlass.Int32(CHUNK_SIZE)
                    out_pipe.consumer_wait(out_wait)
                    o_view = cute.domain_offset((c_start, v_start, cutlass.Int32(0)), out_tma)
                    o_tile = cute.zipped_divide(o_view[None, None, v_head], (CHUNK_SIZE, self.state_value_tile))[
                        ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
                    ]
                    o_smem, o_gmem = cpasync.tma_partition(
                        out_atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(s_out[None, None, out_wait.index], 0, 2),
                        cute.group_modes(o_tile, 0, 2),
                    )
                    cute.arch.fence_view_async_shared()
                    cute.copy(out_atom, o_smem, o_gmem)
                    store_pipe.producer_commit()
                    if lc > cutlass.Int32(0):
                        store_pipe.producer_acquire()
                    cute.arch.sync_warp()
                    if lc > cutlass.Int32(0):
                        out_pipe.consumer_release(out_rel)
                        out_rel.advance()
                    if lc + cutlass.Int32(1) == seq_chunks:
                        store_pipe.producer_tail()
                        cute.arch.sync_warp()
                        out_pipe.consumer_release(out_rel)
                        out_rel.advance()
                    out_wait.advance()

        elif wg == cutlass.Int32(1):
            cute.arch.setmaxregister_increase(_K2_STATE_REGS_V64 if self.mid_v64 else _K2_STATE_REGS_V128)
            state_v_start = v_start
            state_thr = state_mma.get_slice(tid)
            tok64_thr = tok64_mma.get_slice(tid)
            token_coords = tok64_thr.partition_C(cute.make_identity_tensor((self.state_value_tile, CHUNK_SIZE)))
            state_acc = state_thr.make_fragment_C(state_thr.partition_shape_C((self.state_value_tile, HEAD_SIZE)))

            u0_s2r_atom = cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4),
                cutlass.BFloat16,
            )
            u0_s2r_copy = cute.make_tiled_copy_C(u0_s2r_atom, tok64_mma)
            u0_copy_thr = u0_s2r_copy.get_slice(tid)
            s_u0_wg_vt = cute.local_tile(s_u0_vt, (self.state_value_tile, CHUNK_SIZE), (0, 0, None))

            out_r2s_atom = cute.make_copy_atom(
                warp.StMatrix8x8x16bOp(transpose=True, num_matrices=4),
                cutlass.BFloat16,
            )
            out_r2s_copy = cute.make_tiled_copy_C(out_r2s_atom, tok64_mma)
            out_copy_thr = out_r2s_copy.get_slice(tid)
            s_out_wg_vt = cute.local_tile(s_out_vt, (self.state_value_tile, CHUNK_SIZE), (0, 0, None))

            if cutlass.const_expr(self.has_initial_state):
                init_slot = cutlass.Int32(0)
                has_valid_init = cutlass.Boolean(True)
                if cutlass.const_expr(self.use_initial_state_indices):
                    init_slot = cutlass.Int32(initial_state_indices[cutlass.Int32(0)])
                    has_valid_init = init_slot >= cutlass.Int32(0)
                if has_valid_init:
                    init_coords = state_thr.partition_C(cute.make_identity_tensor((self.state_value_tile, HEAD_SIZE)))
                    _load_state_cs_f32x2(state_acc, init_coords, initial_state, init_slot, v_head, state_v_start)
                else:
                    state_acc.fill(0.0)
            else:
                state_acc.fill(0.0)

            in_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.s0_in_stages)
            out_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.s0_out_stages)
            out_acc = tok64_thr.make_fragment_C(tok64_thr.partition_shape_C((self.state_value_tile, CHUNK_SIZE)))
            out_src = out_copy_thr.retile(out_acc)
            out_pub = cute.make_fragment_like(out_src, cutlass.BFloat16)

            if cutlass.const_expr(not self.has_initial_state):
                st0 = in_cons.index
                sw_acc0 = tok64_thr.make_fragment_C(tok64_thr.partition_shape_C((self.state_value_tile, CHUNK_SIZE)))
                in_pipe.consumer_wait(in_cons, in_pipe.consumer_try_wait(in_cons))

                u0_src0_raw = u0_copy_thr.partition_S(s_u0_wg_vt[(None, None, st0)])
                u0_src0 = cute.make_tensor(u0_src0_raw.iterator.align(16), u0_src0_raw.layout)
                sw_retiled0 = u0_copy_thr.retile(sw_acc0)
                u0_frag0 = cute.make_fragment_like(sw_retiled0, cutlass.BFloat16)
                cute.copy(u0_s2r_copy, u0_src0, u0_frag0)
                sw_retiled0.store(u0_frag0.load().to(cutlass.Float32))

                val_new_a0 = _make_acc_into_op(sw_acc0, tok64_mma)
                aqk_op0 = tok64_thr.make_fragment_B(tok64_thr.partition_B(s_aqk[None, None, st0]))
                _fence_register_fragment(val_new_a0)
                warpgroup.fence()
                _wgmma_gemm(tok64_mma, out_acc, val_new_a0, aqk_op0, False)
                warpgroup.commit_group()
                cute.arch.sync_warp()

                for peel_base in cutlass.range_constexpr(0, cute.size(sw_acc0), 4):
                    _, peel_ti0 = token_coords[peel_base]
                    peel_td0, peel_td1 = _load_gf_pair(s_gf, 1, peel_ti0, st0)
                    sw_acc0[peel_base] = sw_acc0[peel_base] * peel_td0
                    sw_acc0[peel_base + 1] = sw_acc0[peel_base + 1] * peel_td1
                    sw_acc0[peel_base + 2] = sw_acc0[peel_base + 2] * peel_td0
                    sw_acc0[peel_base + 3] = sw_acc0[peel_base + 3] * peel_td1
                val_dec_a0 = _make_acc_into_op(sw_acc0, state_mma)
                k_ds_op0 = state_thr.make_fragment_B(state_thr.partition_B(s_k_ds[None, None, st0]))
                _fence_register_fragment(val_dec_a0)
                warpgroup.fence()
                _wgmma_gemm(state_mma, state_acc, val_dec_a0, k_ds_op0, False)
                warpgroup.commit_group()

                warpgroup.wait_group(1)
                out_pub.store(out_src.load().to(cutlass.BFloat16))
                out_pipe.producer_acquire(out_prod)
                out_dst0_raw = out_copy_thr.partition_D(s_out_wg_vt[(None, None, out_prod.index)])
                out_dst0 = cute.make_tensor(out_dst0_raw.iterator.align(16), out_dst0_raw.layout)
                cute.copy(out_r2s_copy, out_pub, out_dst0)
                cute.arch.fence_proxy("async.shared", space="cta")
                out_pipe.producer_commit(out_prod)
                out_prod.advance()
                warpgroup.wait_group(0)

                in_pipe.consumer_release(in_cons)
                in_cons.advance()

            start_lc = 1 if cutlass.const_expr(not self.has_initial_state) else 0
            for _ in cutlass.range(start_lc, seq_chunks, unroll=1):
                st = in_cons.index
                sw_acc = tok64_thr.make_fragment_C(tok64_thr.partition_shape_C((self.state_value_tile, CHUNK_SIZE)))
                ready = in_pipe.consumer_try_wait(in_cons)
                w_b = tok64_thr.make_fragment_B(tok64_thr.partition_B(s_w[None, None, st]))
                q_b = tok64_thr.make_fragment_B(tok64_thr.partition_B(s_q[None, None, st]))
                state_a = _make_acc_into_op(state_acc, tok64_mma)
                _fence_register_fragment(state_a)
                in_pipe.consumer_wait(in_cons, ready)
                warpgroup.fence()
                _wgmma_gemm(tok64_mma, sw_acc, state_a, w_b, False)
                warpgroup.commit_group()
                _wgmma_gemm(tok64_mma, out_acc, state_a, q_b, False)
                warpgroup.commit_group()
                chunk_decay = s_gf[cutlass.Int32(0), cutlass.Int32(CHUNK_SIZE - 1), st]
                if cutlass.const_expr(self.fold_scale):
                    chunk_decay = chunk_decay * scale
                for dec_i in cutlass.range(cute.size(state_acc), unroll_full=True):
                    state_acc[dec_i] = state_acc[dec_i] * chunk_decay

                u0_src_raw = u0_copy_thr.partition_S(s_u0_wg_vt[(None, None, st)])
                u0_src = cute.make_tensor(u0_src_raw.iterator.align(16), u0_src_raw.layout)
                sw_retiled = u0_copy_thr.retile(sw_acc)
                u0_frag = cute.make_fragment_like(sw_retiled, cutlass.BFloat16)
                cute.copy(u0_s2r_copy, u0_src, u0_frag)
                warpgroup.wait_group(1)
                sw_retiled.store(u0_frag.load().to(cutlass.Float32) - sw_retiled.load())

                # Match V128 GDNK2Kernel under REG:168: preload 4 pairs (8 regs) in O1's shadow,
                # retire O1 first (freeing state_a's 32 regs), then load remaining 4 pairs, scale
                # out_acc, and pack val_new_a.
                gf_pre = cute.make_rmem_tensor((8,), cutlass.Float32)
                for gs_pair in cutlass.range_constexpr(4):
                    _, gs_t0 = token_coords[4 * gs_pair]
                    g0, g1 = _load_gf_pair(s_gf, 0, gs_t0, st)
                    if cutlass.const_expr(self.fold_scale):
                        gf_pre[2 * gs_pair] = g0
                        gf_pre[2 * gs_pair + 1] = g1
                    else:
                        gf_pre[2 * gs_pair] = g0 * scale
                        gf_pre[2 * gs_pair + 1] = g1 * scale

                warpgroup.wait_group(0)

                gf_post = cute.make_rmem_tensor((8,), cutlass.Float32)
                for gs_pair in cutlass.range_constexpr(4):
                    _, gs_t0 = token_coords[16 + 4 * gs_pair]
                    g0, g1 = _load_gf_pair(s_gf, 0, gs_t0, st)
                    gf_post[2 * gs_pair] = g0
                    gf_post[2 * gs_pair + 1] = g1

                for base in cutlass.range_constexpr(0, cute.size(out_acc), 4):
                    if cutlass.const_expr(base < 16):
                        gs0 = gf_pre[base // 2]
                        gs1 = gf_pre[base // 2 + 1]
                    else:
                        gs0 = gf_post[(base - 16) // 2]
                        gs1 = gf_post[(base - 16) // 2 + 1]
                        if cutlass.const_expr(not self.fold_scale):
                            gs0 = gs0 * scale
                            gs1 = gs1 * scale
                    out_acc[base] = out_acc[base] * gs0
                    out_acc[base + 1] = out_acc[base + 1] * gs1
                    out_acc[base + 2] = out_acc[base + 2] * gs0
                    out_acc[base + 3] = out_acc[base + 3] * gs1

                val_new_a = _make_acc_into_op(sw_acc, tok64_mma)
                aqk_op = tok64_thr.make_fragment_B(tok64_thr.partition_B(s_aqk[None, None, st]))
                _fence_register_fragment(val_new_a)
                _fence_register_fragment(out_acc)
                warpgroup.fence()
                _wgmma_gemm(tok64_mma, out_acc, val_new_a, aqk_op, True)
                warpgroup.commit_group()
                cute.arch.sync_warp()

                for base in cutlass.range_constexpr(0, cute.size(sw_acc), 4):
                    _, ti0 = token_coords[base]
                    td0, td1 = _load_gf_pair(s_gf, 1, ti0, st)
                    sw_acc[base] = sw_acc[base] * td0
                    sw_acc[base + 1] = sw_acc[base + 1] * td1
                    sw_acc[base + 2] = sw_acc[base + 2] * td0
                    sw_acc[base + 3] = sw_acc[base + 3] * td1
                val_dec_a = _make_acc_into_op(sw_acc, state_mma)
                k_ds_op = state_thr.make_fragment_B(state_thr.partition_B(s_k_ds[None, None, st]))
                _fence_register_fragment(val_dec_a)
                _fence_register_fragment(state_acc)
                warpgroup.fence()
                _wgmma_gemm(state_mma, state_acc, val_dec_a, k_ds_op, True)
                warpgroup.commit_group()

                warpgroup.wait_group(1)
                out_pub.store(out_src.load().to(cutlass.BFloat16))
                out_pipe.producer_acquire(out_prod)
                out_dst_raw = out_copy_thr.partition_D(s_out_wg_vt[(None, None, out_prod.index)])
                out_dst = cute.make_tensor(out_dst_raw.iterator.align(16), out_dst_raw.layout)
                cute.copy(out_r2s_copy, out_pub, out_dst)
                cute.arch.fence_proxy("async.shared", space="cta")
                out_pipe.producer_commit(out_prod)
                out_prod.advance()
                warpgroup.wait_group(0)

                in_pipe.consumer_release(in_cons)
                in_cons.advance()

            final_coords = state_thr.partition_C(cute.make_identity_tensor((self.state_value_tile, HEAD_SIZE)))
            _store_state_cs_f32x2(state_acc, final_coords, states_p1, cutlass.Int32(0), v_head, state_v_start)
        else:
            cute.arch.setmaxregister_decrease(_K2_PRODUCER_REGS_V128)

    @cute.jit
    def _run_role_p1a(
        self,
        role_cta: cutlass.Int32,
        wg: cutlass.Int32,
        tid: cutlass.Int32,
        storage,
        k_atom: cute.CopyAtom,
        k_tma: cute.Tensor,
        w_atom: cute.CopyAtom,
        w_tma: cute.Tensor,
        p1a_u0_atom: cute.CopyAtom,
        p1a_u0_tma: cute.Tensor,
        gf_atom: cute.CopyAtom,
        gf_tma: cute.Tensor,
        cu_p1: cute.Tensor,
        so_p1: cute.Tensor,
        initial_state_indices: cute.Tensor,
        initial_state: cute.Tensor,
        states_p1: cute.Tensor,
        num_q_heads: cutlass.Int32,
        num_v_heads: cutlass.Int32,
        scale: cutlass.Float32,
        state_mma: cute.TiledMma,
        tok64_mma: cute.TiledMma,
        qk_p1a_layout: cute.ComposedLayout,
        u0_p1a_layout: cute.ComposedLayout,
        gf_p1a_layout: cute.Layout,
    ) -> None:
        warp_idx = cute.arch.make_warp_uniform(tid // 32)
        mid_vtiles = cutlass.Int32(self.mid_value_tiles)
        per_split = num_v_heads * mid_vtiles
        local_split = role_cta // per_split
        rem = role_cta - local_split * per_split
        v_head = rem // mid_vtiles
        v_tile_idx = rem - v_head * mid_vtiles
        v_start = v_tile_idx * cutlass.Int32(self.mid_value_tile)
        group_size = num_v_heads // num_q_heads
        q_head = v_head // group_size

        split_idx = local_split
        if cutlass.const_expr(self.split0_direct):
            split_idx = local_split + cutlass.Int32(1)
        seq_start = cutlass.Int32(cu_p1[split_idx])
        chunk_base = cutlass.Int32(so_p1[split_idx])
        seq_chunks = cutlass.Int32(so_p1[split_idx + cutlass.Int32(1)]) - chunk_base

        raw = storage.arena.data_ptr()
        k_ptr = raw + cute.cosize(qk_p1a_layout)
        u0_ptr = k_ptr + cute.cosize(qk_p1a_layout)
        s_w = self._arena_view(raw, qk_p1a_layout)
        s_k_sd = self._arena_view(k_ptr, qk_p1a_layout)
        s_k_ds = self._arena_view(k_ptr, cute.select(qk_p1a_layout, [1, 0, 2]))
        s_u0 = self._arena_view(u0_ptr, u0_p1a_layout)
        s_u0_vt = self._arena_view(u0_ptr, cute.select(u0_p1a_layout, [1, 0, 2]))
        s_gf = storage.gf_buf.get_tensor(gf_p1a_layout)

        tx_bytes = 2 * CHUNK_SIZE * HEAD_SIZE * 2 + CHUNK_SIZE * self.mid_value_tile * 2 + 2 * CHUNK_SIZE * 4
        num_state_wgs = 1 if self.mid_v64 else 2
        in_pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.in_barriers.data_ptr(),
            num_stages=self.p1a_in_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, num_state_wgs * (_WARP_GROUP_SIZE // 32)),
            tx_count=tx_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        cute.arch.sync_threads()

        if wg == cutlass.Int32(0):
            cute.arch.setmaxregister_decrease(_K2_PRODUCER_REGS_V64 if self.mid_v64 else _K2_PRODUCER_REGS_V128)
            if warp_idx == cutlass.Int32(0):
                in_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.p1a_in_stages)
                w_smem, w_gmem = cpasync.tma_partition(
                    w_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(s_w, 0, 2),
                    cute.group_modes(cute.local_tile(w_tma, (CHUNK_SIZE, HEAD_SIZE), (0, 0, None)), 0, 2),
                )
                gf_smem, gf_gmem = cpasync.tma_partition(
                    gf_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(s_gf, 0, 2),
                    cute.group_modes(cute.local_tile(gf_tma, (2, CHUNK_SIZE), (0, 0, None)), 0, 2),
                )
                if cutlass.const_expr(self.mid_v64):
                    u0_base_view = cute.domain_offset((cutlass.Int32(0), v_start, cutlass.Int32(0)), p1a_u0_tma)
                else:
                    u0_smem, u0_gmem = cpasync.tma_partition(
                        p1a_u0_atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(s_u0, 0, 2),
                        cute.group_modes(cute.local_tile(p1a_u0_tma, (CHUNK_SIZE, VALUE_SIZE), (0, 0, None)), 0, 2),
                    )

                for step in cutlass.range(seq_chunks, unroll=1):
                    g_chunk = chunk_base + step
                    vh_idx = g_chunk * num_v_heads + v_head
                    c_start = seq_start + step * cutlass.Int32(CHUNK_SIZE)
                    k_view = cute.domain_offset((c_start, cutlass.Int32(0), cutlass.Int32(0)), k_tma)
                    k_tile = cute.zipped_divide(k_view[None, None, q_head], (CHUNK_SIZE, HEAD_SIZE))[
                        ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
                    ]
                    st = in_prod.index
                    k_s, k_g_p = cpasync.tma_partition(
                        k_atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(s_k_sd[None, None, st], 0, 2),
                        cute.group_modes(k_tile, 0, 2),
                    )
                    in_pipe.producer_acquire(in_prod)
                    bar = in_pipe.producer_get_barrier(in_prod)
                    cute.copy(k_atom, k_g_p, k_s, tma_bar_ptr=bar)
                    cute.copy(w_atom, w_gmem[(None, vh_idx)], w_smem[(None, st)], tma_bar_ptr=bar)
                    if cutlass.const_expr(self.mid_v64):
                        u0_tile = cute.zipped_divide(u0_base_view[None, None, vh_idx], (CHUNK_SIZE, self.mid_value_tile))[
                            ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
                        ]
                        u0_s, u0_g_p = cpasync.tma_partition(
                            p1a_u0_atom,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(s_u0[None, None, st], 0, 2),
                            cute.group_modes(u0_tile, 0, 2),
                        )
                        cute.copy(p1a_u0_atom, u0_g_p, u0_s, tma_bar_ptr=bar)
                    else:
                        cute.copy(p1a_u0_atom, u0_gmem[(None, vh_idx)], u0_smem[(None, st)], tma_bar_ptr=bar)
                    cute.copy(gf_atom, gf_gmem[(None, vh_idx)], gf_smem[(None, st)], tma_bar_ptr=bar)
                    in_pipe.producer_commit(in_prod)
                    in_prod.advance()

        else:
            cute.arch.setmaxregister_increase(_K2_STATE_REGS_V64 if self.mid_v64 else _K2_STATE_REGS_V128)
            state_slab = wg - cutlass.Int32(1)
            state_v_start = v_start + state_slab * cutlass.Int32(self.state_value_tile)

            state_thr = state_mma.get_slice(tid)
            tok64_thr = tok64_mma.get_slice(tid)
            token_coords = tok64_thr.partition_C(cute.make_identity_tensor((self.state_value_tile, CHUNK_SIZE)))
            state_acc = state_thr.make_fragment_C(state_thr.partition_shape_C((self.state_value_tile, HEAD_SIZE)))

            u0_s2r_atom = cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4),
                cutlass.BFloat16,
            )
            u0_s2r_copy = cute.make_tiled_copy_C(u0_s2r_atom, tok64_mma)
            u0_copy_thr = u0_s2r_copy.get_slice(tid)
            s_u0_wg_vt = cute.local_tile(s_u0_vt, (self.state_value_tile, CHUNK_SIZE), (state_slab, 0, None))

            if cutlass.const_expr(not self.split0_direct and self.has_initial_state):
                if split_idx == cutlass.Int32(0):
                    init_slot = cutlass.Int32(0)
                    has_valid_init = cutlass.Boolean(True)
                    if cutlass.const_expr(self.use_initial_state_indices):
                        init_slot = cutlass.Int32(initial_state_indices[cutlass.Int32(0)])
                        has_valid_init = init_slot >= cutlass.Int32(0)
                    if has_valid_init:
                        init_coords = state_thr.partition_C(cute.make_identity_tensor((self.state_value_tile, HEAD_SIZE)))
                        _load_state_cs_f32x2(state_acc, init_coords, initial_state, init_slot, v_head, state_v_start)
                    else:
                        state_acc.fill(0.0)
                else:
                    state_acc.fill(0.0)
            else:
                state_acc.fill(0.0)

            in_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.p1a_in_stages)
            in_rel = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.p1a_in_stages)
            in_next = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.p1a_in_stages)
            in_next.advance()

            if cutlass.const_expr(self.split0_direct or not self.has_initial_state):
                st0 = in_cons.index
                in_pipe.consumer_wait(in_cons, in_pipe.consumer_try_wait(in_cons))
                k_ds_op0 = state_thr.make_fragment_B(state_thr.partition_B(s_k_ds[None, None, st0]))

                tail0 = cute.make_rmem_tensor((16,), cutlass.Float32)
                for peel_pair in cutlass.range_constexpr(8):
                    _, peel_p_ti0 = token_coords[4 * peel_pair]
                    peel_td0, peel_td1 = _load_gf_pair(s_gf, 1, peel_p_ti0, st0)
                    tail0[2 * peel_pair] = peel_td0
                    tail0[2 * peel_pair + 1] = peel_td1

                u0_src0_raw = u0_copy_thr.partition_S(s_u0_wg_vt[(None, None, st0)])
                u0_src0 = cute.make_tensor(u0_src0_raw.iterator.align(16), u0_src0_raw.layout)
                u0_f32_0 = tok64_thr.make_fragment_C(tok64_thr.partition_shape_C((self.state_value_tile, CHUNK_SIZE)))
                u0_f32_0_retiled = u0_copy_thr.retile(u0_f32_0)
                u0_frag0 = cute.make_fragment_like(u0_f32_0_retiled, cutlass.BFloat16)
                cute.copy(u0_s2r_copy, u0_src0, u0_frag0)
                u0_f32_0_retiled.store(u0_frag0.load().to(cutlass.Float32))

                val_dec_a0 = cute.make_rmem_tensor_like(
                    _convert_c_layout_to_a_layout(u0_f32_0.layout, state_mma.tv_layout_A.shape[1]),
                    cutlass.BFloat16,
                )
                s_mma0 = cute.make_tiled_mma(state_mma.op)
                for peel_kb in cutlass.range_constexpr(4):
                    peel_base0 = 8 * peel_kb
                    peel_base1 = peel_base0 + 4
                    peel_t0 = tail0[4 * peel_kb]
                    peel_t1 = tail0[4 * peel_kb + 1]
                    peel_t2 = tail0[4 * peel_kb + 2]
                    peel_t3 = tail0[4 * peel_kb + 3]
                    tmp0 = cute.make_rmem_tensor((8,), cutlass.Float32)
                    tmp0[0] = u0_f32_0[peel_base0] * peel_t0
                    tmp0[1] = u0_f32_0[peel_base0 + 1] * peel_t1
                    tmp0[2] = u0_f32_0[peel_base0 + 2] * peel_t0
                    tmp0[3] = u0_f32_0[peel_base0 + 3] * peel_t1
                    tmp0[4] = u0_f32_0[peel_base1] * peel_t2
                    tmp0[5] = u0_f32_0[peel_base1 + 1] * peel_t3
                    tmp0[6] = u0_f32_0[peel_base1 + 2] * peel_t2
                    tmp0[7] = u0_f32_0[peel_base1 + 3] * peel_t3
                    val_dec_k0 = val_dec_a0[(None, None, peel_kb)]
                    cute.make_tensor(val_dec_k0.iterator, cute.make_layout(8)).store(tmp0.load().to(cutlass.BFloat16))
                    _fence_register_fragment(val_dec_k0)
                    warpgroup.fence()
                    s_mma0.set(warpgroup.Field.ACCUMULATE, peel_kb != 0)
                    cute.gemm(s_mma0, state_acc, val_dec_k0, k_ds_op0[(None, None, peel_kb)], state_acc)
                warpgroup.commit_group()
                warpgroup.wait_group(0)

                in_pipe.consumer_release(in_cons)
                in_cons.advance()
                in_rel.advance()
                in_next.advance()

            start_lc = 1 if cutlass.const_expr(self.split0_direct or not self.has_initial_state) else 0
            if cutlass.Int32(start_lc) < seq_chunks:
                in_pipe.consumer_wait(in_cons, in_pipe.consumer_try_wait(in_cons))
                for lc in cutlass.range(start_lc, seq_chunks, unroll=1):
                    st = in_cons.index
                    w_b = tok64_thr.make_fragment_B(tok64_thr.partition_B(s_w[None, None, st]))
                    state_a = _make_acc_into_op(state_acc, tok64_mma)
                    _fence_register_fragment(state_a)

                    sw_acc = tok64_thr.make_fragment_C(tok64_thr.partition_shape_C((self.state_value_tile, CHUNK_SIZE)))
                    warpgroup.fence()
                    _wgmma_gemm(tok64_mma, sw_acc, state_a, w_b, False)
                    warpgroup.commit_group()
                    if lc > cutlass.Int32(start_lc):
                        in_pipe.consumer_release(in_rel)

                    k_ds_op = state_thr.make_fragment_B(state_thr.partition_B(s_k_ds[None, None, st]))

                    tail = cute.make_rmem_tensor((16,), cutlass.Float32)
                    for pair in cutlass.range_constexpr(8):
                        _, p_ti0 = token_coords[4 * pair]
                        td0, td1 = _load_gf_pair(s_gf, 1, p_ti0, st)
                        tail[2 * pair] = td0
                        tail[2 * pair + 1] = td1

                    u0_src_raw = u0_copy_thr.partition_S(s_u0_wg_vt[(None, None, st)])
                    u0_src = cute.make_tensor(u0_src_raw.iterator.align(16), u0_src_raw.layout)
                    u0_f32 = tok64_thr.make_fragment_C(tok64_thr.partition_shape_C((self.state_value_tile, CHUNK_SIZE)))
                    u0_f32_retiled = u0_copy_thr.retile(u0_f32)
                    u0_frag = cute.make_fragment_like(u0_f32_retiled, cutlass.BFloat16)
                    cute.copy(u0_s2r_copy, u0_src, u0_frag)

                    chunk_decay = s_gf[cutlass.Int32(0), cutlass.Int32(CHUNK_SIZE - 1), st]
                    if cutlass.const_expr(self.fold_scale):
                        chunk_decay = chunk_decay * scale
                    for dec_i in cutlass.range(cute.size(state_acc), unroll_full=True):
                        state_acc[dec_i] = state_acc[dec_i] * chunk_decay
                    _fence_register_fragment(state_acc)

                    u0_f32_retiled.store(u0_frag.load().to(cutlass.Float32))
                    for base in cutlass.range_constexpr(0, cute.size(u0_f32), 4):
                        td0 = tail[base // 2]
                        td1 = tail[base // 2 + 1]
                        u0_f32[base] = u0_f32[base] * td0
                        u0_f32[base + 1] = u0_f32[base + 1] * td1
                        u0_f32[base + 2] = u0_f32[base + 2] * td0
                        u0_f32[base + 3] = u0_f32[base + 3] * td1
                    for ti in cutlass.range_constexpr(16):
                        tail[ti] = -tail[ti]

                    warpgroup.wait_group(0)

                    val_dec_a = cute.make_rmem_tensor_like(
                        _convert_c_layout_to_a_layout(sw_acc.layout, state_mma.tv_layout_A.shape[1]),
                        cutlass.BFloat16,
                    )
                    s_mma = cute.make_tiled_mma(state_mma.op)
                    s_mma.set(warpgroup.Field.ACCUMULATE, True)
                    for k_block in cutlass.range_constexpr(4):
                        base0 = 8 * k_block
                        base1 = base0 + 4
                        nt0 = tail[4 * k_block]
                        nt1 = tail[4 * k_block + 1]
                        nt2 = tail[4 * k_block + 2]
                        nt3 = tail[4 * k_block + 3]
                        tmp = cute.make_rmem_tensor((8,), cutlass.Float32)
                        tmp[0] = sw_acc[base0] * nt0 + u0_f32[base0]
                        tmp[1] = sw_acc[base0 + 1] * nt1 + u0_f32[base0 + 1]
                        tmp[2] = sw_acc[base0 + 2] * nt0 + u0_f32[base0 + 2]
                        tmp[3] = sw_acc[base0 + 3] * nt1 + u0_f32[base0 + 3]
                        tmp[4] = sw_acc[base1] * nt2 + u0_f32[base1]
                        tmp[5] = sw_acc[base1 + 1] * nt3 + u0_f32[base1 + 1]
                        tmp[6] = sw_acc[base1 + 2] * nt2 + u0_f32[base1 + 2]
                        tmp[7] = sw_acc[base1 + 3] * nt3 + u0_f32[base1 + 3]
                        val_dec_k = val_dec_a[(None, None, k_block)]
                        cute.make_tensor(val_dec_k.iterator, cute.make_layout(8)).store(tmp.load().to(cutlass.BFloat16))
                        _fence_register_fragment(val_dec_k)
                        warpgroup.fence()
                        cute.gemm(s_mma, state_acc, val_dec_k, k_ds_op[(None, None, k_block)], state_acc)
                    warpgroup.commit_group()
                    if lc + cutlass.Int32(1) < seq_chunks:
                        in_pipe.consumer_wait(in_next, in_pipe.consumer_try_wait(in_next))
                    warpgroup.wait_group(0)

                    if lc > cutlass.Int32(start_lc):
                        in_rel.advance()
                    in_cons.advance()
                    in_next.advance()
                in_pipe.consumer_release(in_rel)
                in_rel.advance()

            final_coords = state_thr.partition_C(cute.make_identity_tensor((self.state_value_tile, HEAD_SIZE)))
            _store_state_cs_f32x2(state_acc, final_coords, states_p1, split_idx, v_head, state_v_start)

    @cute.jit
    def _run_role_p1b(
        self,
        role_cta: cutlass.Int32,
        wg: cutlass.Int32,
        tid: cutlass.Int32,
        storage,
        k_atom: cute.CopyAtom,
        k_tma: cute.Tensor,
        w_atom: cute.CopyAtom,
        w_tma: cute.Tensor,
        gf_atom: cute.CopyAtom,
        gf_tma: cute.Tensor,
        cu_p1: cute.Tensor,
        so_p1: cute.Tensor,
        m_mid: cute.Tensor,
        num_q_heads: cutlass.Int32,
        num_v_heads: cutlass.Int32,
        scale: cutlass.Float32,
        state_mma: cute.TiledMma,
        tok64_mma: cute.TiledMma,
        qk_p1b_layout: cute.ComposedLayout,
        gf_p1b_layout: cute.Layout,
    ) -> None:
        warp_idx = cute.arch.make_warp_uniform(tid // 32)
        mid_vtiles = cutlass.Int32(self.mid_value_tiles)
        per_split = num_v_heads * mid_vtiles
        mid_idx = role_cta // per_split
        rem = role_cta - mid_idx * per_split
        v_head = rem // mid_vtiles
        v_tile_idx = rem - v_head * mid_vtiles
        v_start = v_tile_idx * cutlass.Int32(self.mid_value_tile)
        group_size = num_v_heads // num_q_heads
        q_head = v_head // group_size

        split_idx = mid_idx + cutlass.Int32(1)
        seq_start = cutlass.Int32(cu_p1[split_idx])
        chunk_base = cutlass.Int32(so_p1[split_idx])
        seq_chunks = cutlass.Int32(so_p1[split_idx + cutlass.Int32(1)]) - chunk_base

        raw = storage.arena.data_ptr()
        k_ptr = raw + cute.cosize(qk_p1b_layout)
        s_w = self._arena_view(raw, qk_p1b_layout)
        s_k_sd = self._arena_view(k_ptr, qk_p1b_layout)
        s_k_ds = self._arena_view(k_ptr, cute.select(qk_p1b_layout, [1, 0, 2]))
        s_gf = storage.gf_buf.get_tensor(gf_p1b_layout)

        tx_bytes = 2 * CHUNK_SIZE * HEAD_SIZE * 2 + 2 * CHUNK_SIZE * 4
        num_state_wgs = 1 if self.mid_v64 else 2
        in_pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.in_barriers.data_ptr(),
            num_stages=self.p1b_in_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, num_state_wgs * (_WARP_GROUP_SIZE // 32)),
            tx_count=tx_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        cute.arch.sync_threads()

        if wg == cutlass.Int32(0):
            cute.arch.setmaxregister_decrease(_K2_PRODUCER_REGS_V64 if self.mid_v64 else _K2_PRODUCER_REGS_V128)
            if warp_idx == cutlass.Int32(0):
                in_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.p1b_in_stages)
                w_smem, w_gmem = cpasync.tma_partition(
                    w_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(s_w, 0, 2),
                    cute.group_modes(cute.local_tile(w_tma, (CHUNK_SIZE, HEAD_SIZE), (0, 0, None)), 0, 2),
                )
                gf_smem, gf_gmem = cpasync.tma_partition(
                    gf_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(s_gf, 0, 2),
                    cute.group_modes(cute.local_tile(gf_tma, (2, CHUNK_SIZE), (0, 0, None)), 0, 2),
                )
                for step in cutlass.range(seq_chunks, unroll=1):
                    g_chunk = chunk_base + step
                    vh_idx = g_chunk * num_v_heads + v_head
                    c_start = seq_start + step * cutlass.Int32(CHUNK_SIZE)
                    k_view = cute.domain_offset((c_start, cutlass.Int32(0), cutlass.Int32(0)), k_tma)
                    k_tile = cute.zipped_divide(k_view[None, None, q_head], (CHUNK_SIZE, HEAD_SIZE))[
                        ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
                    ]
                    st = in_prod.index
                    k_s, k_g_p = cpasync.tma_partition(
                        k_atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(s_k_sd[None, None, st], 0, 2),
                        cute.group_modes(k_tile, 0, 2),
                    )
                    in_pipe.producer_acquire(in_prod)
                    bar = in_pipe.producer_get_barrier(in_prod)
                    cute.copy(k_atom, k_g_p, k_s, tma_bar_ptr=bar)
                    cute.copy(w_atom, w_gmem[(None, vh_idx)], w_smem[(None, st)], tma_bar_ptr=bar)
                    cute.copy(gf_atom, gf_gmem[(None, vh_idx)], gf_smem[(None, st)], tma_bar_ptr=bar)
                    in_pipe.producer_commit(in_prod)
                    in_prod.advance()

        else:
            cute.arch.setmaxregister_increase(_K2_STATE_REGS_V64 if self.mid_v64 else _K2_STATE_REGS_V128)
            state_slab = wg - cutlass.Int32(1)
            state_v_start = v_start + state_slab * cutlass.Int32(self.state_value_tile)

            state_thr = state_mma.get_slice(tid)
            tok64_thr = tok64_mma.get_slice(tid)
            token_coords = tok64_thr.partition_C(cute.make_identity_tensor((self.state_value_tile, CHUNK_SIZE)))
            state_acc = state_thr.make_fragment_C(state_thr.partition_shape_C((self.state_value_tile, HEAD_SIZE)))

            # Initialize directly to I_128 in registers (eliminates HBM eye allocation & read).
            init_coords = state_thr.partition_C(cute.make_identity_tensor((self.state_value_tile, HEAD_SIZE)))
            for init_base in cutlass.range_constexpr(0, cute.size(state_acc), 4):
                for init_off in cutlass.range_constexpr(4):
                    init_elem = init_base + init_off
                    init_vi, init_ki = init_coords[init_elem]
                    init_val = cutlass.Float32(0.0)
                    if state_v_start + init_vi == init_ki:
                        init_val = cutlass.Float32(1.0)
                    state_acc[init_elem] = init_val

            in_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.p1b_in_stages)
            in_rel = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.p1b_in_stages)
            in_next = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.p1b_in_stages)
            in_next.advance()

            if seq_chunks > cutlass.Int32(0):
                in_pipe.consumer_wait(in_cons, in_pipe.consumer_try_wait(in_cons))
                for lc in cutlass.range(seq_chunks, unroll=1):
                    st = in_cons.index
                    w_b = tok64_thr.make_fragment_B(tok64_thr.partition_B(s_w[None, None, st]))
                    tr_state_a = _make_acc_into_op(state_acc, tok64_mma)
                    _fence_register_fragment(tr_state_a)

                    sw_acc = tok64_thr.make_fragment_C(tok64_thr.partition_shape_C((self.state_value_tile, CHUNK_SIZE)))
                    warpgroup.fence()
                    _wgmma_gemm(tok64_mma, sw_acc, tr_state_a, w_b, False)
                    warpgroup.commit_group()
                    if lc > cutlass.Int32(0):
                        in_pipe.consumer_release(in_rel)

                    k_ds_op = state_thr.make_fragment_B(state_thr.partition_B(s_k_ds[None, None, st]))

                    neg_tail = cute.make_rmem_tensor((16,), cutlass.Float32)
                    for pair in cutlass.range_constexpr(8):
                        _, p_ti0 = token_coords[4 * pair]
                        td0, td1 = _load_gf_pair(s_gf, 1, p_ti0, st)
                        neg_tail[2 * pair] = -td0
                        neg_tail[2 * pair + 1] = -td1

                    chunk_decay = s_gf[cutlass.Int32(0), cutlass.Int32(CHUNK_SIZE - 1), st]
                    if cutlass.const_expr(self.fold_scale):
                        chunk_decay = chunk_decay * scale
                    for dec_i in cutlass.range(cute.size(state_acc), unroll_full=True):
                        state_acc[dec_i] = state_acc[dec_i] * chunk_decay
                    _fence_register_fragment(state_acc)

                    warpgroup.wait_group(0)

                    val_dec_a = cute.make_rmem_tensor_like(
                        _convert_c_layout_to_a_layout(sw_acc.layout, state_mma.tv_layout_A.shape[1]),
                        cutlass.BFloat16,
                    )
                    s_mma = cute.make_tiled_mma(state_mma.op)
                    s_mma.set(warpgroup.Field.ACCUMULATE, True)
                    for k_block in cutlass.range_constexpr(4):
                        base0 = 8 * k_block
                        base1 = base0 + 4
                        nt0 = neg_tail[4 * k_block]
                        nt1 = neg_tail[4 * k_block + 1]
                        nt2 = neg_tail[4 * k_block + 2]
                        nt3 = neg_tail[4 * k_block + 3]
                        tmp = cute.make_rmem_tensor((8,), cutlass.Float32)
                        tmp[0] = sw_acc[base0] * nt0
                        tmp[1] = sw_acc[base0 + 1] * nt1
                        tmp[2] = sw_acc[base0 + 2] * nt0
                        tmp[3] = sw_acc[base0 + 3] * nt1
                        tmp[4] = sw_acc[base1] * nt2
                        tmp[5] = sw_acc[base1 + 1] * nt3
                        tmp[6] = sw_acc[base1 + 2] * nt2
                        tmp[7] = sw_acc[base1 + 3] * nt3
                        val_dec_k = val_dec_a[(None, None, k_block)]
                        cute.make_tensor(val_dec_k.iterator, cute.make_layout(8)).store(tmp.load().to(cutlass.BFloat16))
                        _fence_register_fragment(val_dec_k)
                        warpgroup.fence()
                        cute.gemm(s_mma, state_acc, val_dec_k, k_ds_op[(None, None, k_block)], state_acc)
                    warpgroup.commit_group()
                    if lc + cutlass.Int32(1) < seq_chunks:
                        in_pipe.consumer_wait(in_next, in_pipe.consumer_try_wait(in_next))
                    warpgroup.wait_group(0)

                    if lc > cutlass.Int32(0):
                        in_rel.advance()
                    in_cons.advance()
                    in_next.advance()
                in_pipe.consumer_release(in_rel)
                in_rel.advance()

            final_coords = state_thr.partition_C(cute.make_identity_tensor((self.state_value_tile, HEAD_SIZE)))
            _store_state_cs_f32x2(state_acc, final_coords, m_mid, mid_idx, v_head, state_v_start)

    @cute.kernel
    def kernel(
        self,
        q_atom: cute.CopyAtom | None,
        q_tma: cute.Tensor | None,
        k_atom: cute.CopyAtom,
        k_tma: cute.Tensor,
        w_atom: cute.CopyAtom,
        w_tma: cute.Tensor,
        s0_u0_atom: cute.CopyAtom | None,
        s0_u0_tma: cute.Tensor | None,
        p1a_u0_atom: cute.CopyAtom,
        p1a_u0_tma: cute.Tensor,
        aqk_atom: cute.CopyAtom | None,
        aqk_tma: cute.Tensor | None,
        gf_atom: cute.CopyAtom,
        gf_tma: cute.Tensor,
        out_atom: cute.CopyAtom | None,
        out_tma: cute.Tensor | None,
        cu_p1: cute.Tensor,
        so_p1: cute.Tensor,
        initial_state_indices: cute.Tensor,
        initial_state: cute.Tensor,
        states_p1: cute.Tensor,
        m_mid: cute.Tensor,
        num_partitions: cutlass.Int32,
        num_q_heads: cutlass.Int32,
        num_v_heads: cutlass.Int32,
        scale: cutlass.Float32,
        state_mma: cute.TiledMma,
        tok64_mma: cute.TiledMma,
        qk_s0_layout: cute.ComposedLayout,
        qk_p1a_layout: cute.ComposedLayout,
        qk_p1b_layout: cute.ComposedLayout,
        u0_s0_layout: cute.ComposedLayout,
        u0_p1a_layout: cute.ComposedLayout,
        tok_s0_layout: cute.ComposedLayout,
        out_s0_layout: cute.ComposedLayout,
        gf_s0_layout: cute.Layout,
        gf_p1a_layout: cute.Layout,
        gf_p1b_layout: cute.Layout,
    ) -> None:
        thread, _, _ = cute.arch.thread_idx()
        cta_id, _, _ = cute.arch.block_idx()
        wg = cute.arch.make_warp_uniform(thread // _WARP_GROUP_SIZE)
        tid = thread - wg * _WARP_GROUP_SIZE

        allocator = _SMEM_ALLOCATOR()
        storage = allocator.allocate(self.shared_storage)

        n_mid = num_partitions - cutlass.Int32(2)
        mid_vtiles = cutlass.Int32(self.mid_value_tiles)
        if cutlass.const_expr(self.split0_direct):
            n_s0 = cutlass.Int32(2) * num_v_heads
            n_p1a = n_mid * num_v_heads * mid_vtiles
            if cta_id < n_s0:
                self._run_role_s0(
                    cta_id,
                    wg,
                    tid,
                    storage,
                    q_atom,
                    q_tma,
                    k_atom,
                    k_tma,
                    w_atom,
                    w_tma,
                    s0_u0_atom,
                    s0_u0_tma,
                    aqk_atom,
                    aqk_tma,
                    gf_atom,
                    gf_tma,
                    out_atom,
                    out_tma,
                    cu_p1,
                    so_p1,
                    initial_state_indices,
                    initial_state,
                    states_p1,
                    num_q_heads,
                    num_v_heads,
                    scale,
                    state_mma,
                    tok64_mma,
                    qk_s0_layout,
                    u0_s0_layout,
                    tok_s0_layout,
                    out_s0_layout,
                    gf_s0_layout,
                )
            elif cta_id < n_s0 + n_p1a:
                self._run_role_p1a(
                    cta_id - n_s0,
                    wg,
                    tid,
                    storage,
                    k_atom,
                    k_tma,
                    w_atom,
                    w_tma,
                    p1a_u0_atom,
                    p1a_u0_tma,
                    gf_atom,
                    gf_tma,
                    cu_p1,
                    so_p1,
                    initial_state_indices,
                    initial_state,
                    states_p1,
                    num_q_heads,
                    num_v_heads,
                    scale,
                    state_mma,
                    tok64_mma,
                    qk_p1a_layout,
                    u0_p1a_layout,
                    gf_p1a_layout,
                )
            else:
                self._run_role_p1b(
                    cta_id - n_s0 - n_p1a,
                    wg,
                    tid,
                    storage,
                    k_atom,
                    k_tma,
                    w_atom,
                    w_tma,
                    gf_atom,
                    gf_tma,
                    cu_p1,
                    so_p1,
                    m_mid,
                    num_q_heads,
                    num_v_heads,
                    scale,
                    state_mma,
                    tok64_mma,
                    qk_p1b_layout,
                    gf_p1b_layout,
                )
        else:
            n_p1a = (num_partitions - cutlass.Int32(1)) * num_v_heads * mid_vtiles
            if cta_id < n_p1a:
                self._run_role_p1a(
                    cta_id,
                    wg,
                    tid,
                    storage,
                    k_atom,
                    k_tma,
                    w_atom,
                    w_tma,
                    p1a_u0_atom,
                    p1a_u0_tma,
                    gf_atom,
                    gf_tma,
                    cu_p1,
                    so_p1,
                    initial_state_indices,
                    initial_state,
                    states_p1,
                    num_q_heads,
                    num_v_heads,
                    scale,
                    state_mma,
                    tok64_mma,
                    qk_p1a_layout,
                    u0_p1a_layout,
                    gf_p1a_layout,
                )
            else:
                self._run_role_p1b(
                    cta_id - n_p1a,
                    wg,
                    tid,
                    storage,
                    k_atom,
                    k_tma,
                    w_atom,
                    w_tma,
                    gf_atom,
                    gf_tma,
                    cu_p1,
                    so_p1,
                    m_mid,
                    num_q_heads,
                    num_v_heads,
                    scale,
                    state_mma,
                    tok64_mma,
                    qk_p1b_layout,
                    gf_p1b_layout,
                )
