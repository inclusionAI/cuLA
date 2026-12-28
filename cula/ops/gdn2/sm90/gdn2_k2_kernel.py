# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Stage 2 Hopper SM90a GDN2 WGMMA recurrent state-propagation kernel.

Consumes Stage 1 factorized chunk workspaces via TMA, supports longest-processing-time
(LPT) scheduling for ``N <= 32`` and linear CTA assignment for ``N > 32``, optional
indexed paged state pools (``-1`` sentinel), and non-contiguous 3D value/erase views.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, warpgroup

from . import CHUNK_SIZE, HEAD_SIZE, VALUE_SIZE
from ._common import (
    _FACTOR_BLOCK,
    _FACTOR_SUB_BLOCKS,
    _STATE_VALUE_TILE,
    _WARP_GROUP_SIZE,
    _WGMMA_K,
    _convert_c_layout_to_a_layout,
    _fence_register_fragment,
    _make_acc_into_op,
    _stable_lpt32_sequence,
    _wgmma_gemm,
)

_SMEM_ALLOCATOR = getattr(cutlass, "memory", cutlass.utils).SmemAllocator

_K2_STAGES = 2
_K2_STORE_BARRIER = 1
_K2_WG1_BARRIER = 2
_K2_WG2_BARRIER = 3
_K2_PRODUCER_REGS_V64 = 40
_K2_STATE_REGS_V64 = 248
_K2_PRODUCER_REGS_V128 = 40
_K2_STATE_REGS_V128 = 232


class GDN2K2Kernel:
    """Pure-WGMMA Hopper SM90a recurrence kernel consuming K1 workspaces."""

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
        self.threads_per_cta = (2 if single_state_owner else 3) * _WARP_GROUP_SIZE
        self.out_stages = 2 if single_state_owner else 1

    @cute.jit
    def __call__(
        self,
        v: cute.Tensor,
        w: cute.Tensor,
        ws_q_bar: cute.Tensor,
        ws_erase_bar: cute.Tensor,
        ws_key_tail: cute.Tensor,
        ws_aqk: cute.Tensor,
        ws_akk: cute.Tensor,
        ws_gs_delta: cute.Tensor,
        ws_gamma_end: cute.Tensor,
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
        state_op = warpgroup.MmaF16BF16Op(
            cutlass.BFloat16,
            cutlass.Float32,
            (self.state_value_tile, HEAD_SIZE, _WGMMA_K),
            warpgroup.OperandSource.RMEM,
            OperandMajorMode.K,
            OperandMajorMode.K,
        )
        token_op = warpgroup.MmaF16BF16Op(
            cutlass.BFloat16,
            cutlass.Float32,
            (self.state_value_tile, _FACTOR_BLOCK, _WGMMA_K),
            warpgroup.OperandSource.RMEM,
            OperandMajorMode.K,
            OperandMajorMode.K,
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
        token_mma = cute.make_tiled_mma(cute.make_mma_atom(token_op), cute.make_layout((1, 1, 1)))
        tok64_mma = cute.make_tiled_mma(cute.make_mma_atom(tok64_op), cute.make_layout((1, 1, 1)))

        op_atom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, cutlass.BFloat16)
        key_op_layout = cute.tile_to_shape(op_atom, (CHUNK_SIZE, HEAD_SIZE, _K2_STAGES), (0, 1, 2))
        state_upd_layout = cute.tile_to_shape(op_atom, (HEAD_SIZE, CHUNK_SIZE, _K2_STAGES), (0, 1, 2))
        tok_op_layout = cute.tile_to_shape(op_atom, (CHUNK_SIZE, CHUNK_SIZE, _K2_STAGES), (0, 1, 2))

        vw_atom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW64, cutlass.BFloat16)
        vw_layout = cute.tile_to_shape(vw_atom, (CHUNK_SIZE, self.value_tile, _K2_STAGES), (0, 1, 2))
        out_layout = cute.tile_to_shape(vw_atom, (CHUNK_SIZE, self.value_tile, self.out_stages), (0, 1, 2))
        gs_delta_smem_layout = cute.make_layout(
            (_FACTOR_SUB_BLOCKS, HEAD_SIZE, _K2_STAGES),
            stride=(HEAD_SIZE, 1, _FACTOR_SUB_BLOCKS * HEAD_SIZE),
        )
        gamma_smem_layout = cute.make_layout(
            (8, 16, _K2_STAGES),
            stride=(16, 1, HEAD_SIZE),
        )

        qh_chunks = total_chunks * num_q_heads
        ws_key_g_layout = cute.make_layout((CHUNK_SIZE, HEAD_SIZE, qh_chunks), stride=(HEAD_SIZE, 1, CHUNK_SIZE * HEAD_SIZE))
        ws_kt_g_layout = cute.make_layout((HEAD_SIZE, CHUNK_SIZE, qh_chunks), stride=(CHUNK_SIZE, 1, HEAD_SIZE * CHUNK_SIZE))
        ws_tok_g_layout = cute.make_layout(
            (CHUNK_SIZE, CHUNK_SIZE, qh_chunks), stride=(CHUNK_SIZE, 1, CHUNK_SIZE * CHUNK_SIZE)
        )
        q_bar_g = cute.make_tensor(ws_q_bar.iterator, ws_key_g_layout)
        erase_bar_g = cute.make_tensor(ws_erase_bar.iterator, ws_key_g_layout)
        key_tail_g = cute.make_tensor(ws_key_tail.iterator, ws_kt_g_layout)
        aqk_g = cute.make_tensor(ws_aqk.iterator, ws_tok_g_layout)
        akk_g = cute.make_tensor(ws_akk.iterator, ws_tok_g_layout)
        ws_gsd_g_layout = cute.make_layout(
            (_FACTOR_SUB_BLOCKS, HEAD_SIZE, qh_chunks),
            stride=(HEAD_SIZE, 1, _FACTOR_SUB_BLOCKS * HEAD_SIZE),
        )
        ws_gam_g_layout = cute.make_layout(
            (8, 16, qh_chunks),
            stride=(16, 1, HEAD_SIZE),
        )
        gsd_g = cute.make_tensor(ws_gs_delta.iterator, ws_gsd_g_layout)
        gam_g = cute.make_tensor(ws_gamma_end.iterator, ws_gam_g_layout)

        v_heads = cute.size(v, mode=[1])
        token_extent = cute.size(v, mode=[0])
        if cutlass.const_expr(self.strided_inputs):
            v_g = cute.make_tensor(
                v.iterator, cute.make_layout((token_extent, VALUE_SIZE, v_heads), stride=(v.stride[0], 1, v.stride[1]))
            )
            w_g = cute.make_tensor(
                w.iterator, cute.make_layout((token_extent, VALUE_SIZE, v_heads), stride=(w.stride[0], 1, w.stride[1]))
            )
        else:
            raw_v_layout = cute.make_layout((token_extent, VALUE_SIZE, v_heads), stride=(v_heads * VALUE_SIZE, 1, VALUE_SIZE))
            v_g = cute.make_tensor(v.iterator, raw_v_layout)
            w_g = cute.make_tensor(w.iterator, raw_v_layout)
        out_g = cute.make_tensor(
            output.iterator,
            cute.make_layout((token_extent, VALUE_SIZE, v_heads), stride=(v_heads * VALUE_SIZE, 1, VALUE_SIZE)),
        )

        qbar_atom, qbar_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), q_bar_g, cute.slice_(key_op_layout, (None, None, 0)), (CHUNK_SIZE, HEAD_SIZE)
        )
        ebar_atom, ebar_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            erase_bar_g,
            cute.slice_(key_op_layout, (None, None, 0)),
            (CHUNK_SIZE, HEAD_SIZE),
        )
        kt_atom, kt_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            key_tail_g,
            cute.slice_(state_upd_layout, (None, None, 0)),
            (HEAD_SIZE, CHUNK_SIZE),
        )
        aqk_atom, aqk_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), aqk_g, cute.slice_(tok_op_layout, (None, None, 0)), (CHUNK_SIZE, CHUNK_SIZE)
        )
        akk_atom, akk_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), akk_g, cute.slice_(tok_op_layout, (None, None, 0)), (CHUNK_SIZE, CHUNK_SIZE)
        )
        gsd_atom, gsd_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            gsd_g,
            cute.slice_(gs_delta_smem_layout, (None, None, 0)),
            (_FACTOR_SUB_BLOCKS, HEAD_SIZE),
        )
        gam_atom, gam_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), gam_g, cute.slice_(gamma_smem_layout, (None, None, 0)), (8, 16)
        )
        v_atom, v_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), v_g, cute.slice_(vw_layout, (None, None, 0)), (CHUNK_SIZE, self.value_tile)
        )
        w_atom, w_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), w_g, cute.slice_(vw_layout, (None, None, 0)), (CHUNK_SIZE, self.value_tile)
        )
        out_atom, out_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), out_g, cute.slice_(out_layout, (None, None, 0)), (CHUNK_SIZE, self.value_tile)
        )

        @cute.struct
        class SharedStorage:
            in_barriers: cute.struct.MemRange[cutlass.Int64, 2 * _K2_STAGES]
            out_barriers: cute.struct.MemRange[cutlass.Int64, 2 * self.out_stages]
            q_bar: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(key_op_layout)], 128]
            erase_bar: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(key_op_layout)], 128]
            key_tail: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(state_upd_layout)], 128]
            aqk: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(tok_op_layout)], 128]
            akk: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(tok_op_layout)], 128]
            v_buf: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(vw_layout)], 128]
            w_buf: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(vw_layout)], 128]
            out_buf: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(out_layout)], 128]
            gs_delta_buf: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, cute.cosize(gs_delta_smem_layout)], 128]
            gamma_buf: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, cute.cosize(gamma_smem_layout)], 128]

        self.shared_storage = SharedStorage
        self.kernel(
            qbar_atom,
            qbar_tma,
            ebar_atom,
            ebar_tma,
            kt_atom,
            kt_tma,
            aqk_atom,
            aqk_tma,
            akk_atom,
            akk_tma,
            gsd_atom,
            gsd_tma,
            gam_atom,
            gam_tma,
            v_atom,
            v_tma,
            w_atom,
            w_tma,
            out_atom,
            out_tma,
            ws_gs_delta,
            ws_gamma_end,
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
            token_mma,
            tok64_mma,
            key_op_layout,
            state_upd_layout,
            tok_op_layout,
            vw_layout,
            out_layout,
            gs_delta_smem_layout,
            gamma_smem_layout,
        ).launch(
            grid=(num_sequences * num_v_heads * cutlass.Int32(VALUE_SIZE // self.value_tile), 1, 1),
            block=(self.threads_per_cta, 1, 1),
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        qbar_atom: cute.CopyAtom,
        qbar_tma: cute.Tensor,
        ebar_atom: cute.CopyAtom,
        ebar_tma: cute.Tensor,
        kt_atom: cute.CopyAtom,
        kt_tma: cute.Tensor,
        aqk_atom: cute.CopyAtom,
        aqk_tma: cute.Tensor,
        akk_atom: cute.CopyAtom,
        akk_tma: cute.Tensor,
        gsd_atom: cute.CopyAtom,
        gsd_tma: cute.Tensor,
        gam_atom: cute.CopyAtom,
        gam_tma: cute.Tensor,
        v_atom: cute.CopyAtom,
        v_tma: cute.Tensor,
        w_atom: cute.CopyAtom,
        w_tma: cute.Tensor,
        out_atom: cute.CopyAtom,
        out_tma: cute.Tensor,
        ws_gs_delta: cute.Tensor,
        ws_gamma_end: cute.Tensor,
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
        token_mma: cute.TiledMma,
        tok64_mma: cute.TiledMma,
        key_op_layout: cute.ComposedLayout,
        state_upd_layout: cute.ComposedLayout,
        tok_op_layout: cute.ComposedLayout,
        vw_layout: cute.ComposedLayout,
        out_layout: cute.ComposedLayout,
        gs_delta_smem_layout: cute.Layout,
        gamma_smem_layout: cute.Layout,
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
                seq = _stable_lpt32_sequence(cu_seqlens, raw_seq, num_sequences, lane_idx)
            seq_start = cutlass.Int32(cu_seqlens[seq])
            seq_end = cutlass.Int32(cu_seqlens[seq + cutlass.Int32(1)])
            chunk_base = cutlass.Int32(seq_chunk_offsets[seq])
        seq_len = seq_end - seq_start
        seq_chunks = (seq_len + cutlass.Int32(CHUNK_SIZE - 1)) // cutlass.Int32(CHUNK_SIZE)

        allocator = _SMEM_ALLOCATOR()
        storage = allocator.allocate(self.shared_storage)
        s_qbar = storage.q_bar.get_tensor(key_op_layout.outer, swizzle=key_op_layout.inner)
        s_ebar = storage.erase_bar.get_tensor(key_op_layout.outer, swizzle=key_op_layout.inner)
        s_kt = storage.key_tail.get_tensor(state_upd_layout.outer, swizzle=state_upd_layout.inner)
        s_aqk = storage.aqk.get_tensor(tok_op_layout.outer, swizzle=tok_op_layout.inner)
        s_akk = storage.akk.get_tensor(tok_op_layout.outer, swizzle=tok_op_layout.inner)
        s_v = storage.v_buf.get_tensor(vw_layout.outer, swizzle=vw_layout.inner)
        s_w = storage.w_buf.get_tensor(vw_layout.outer, swizzle=vw_layout.inner)
        s_out = storage.out_buf.get_tensor(out_layout.outer, swizzle=out_layout.inner)
        s_gs_delta = storage.gs_delta_buf.get_tensor(gs_delta_smem_layout)
        s_gamma = storage.gamma_buf.get_tensor(gamma_smem_layout)

        tx_bytes = (
            3 * CHUNK_SIZE * HEAD_SIZE * 2
            + 2 * CHUNK_SIZE * CHUNK_SIZE * 2
            + 2 * CHUNK_SIZE * self.value_tile * 2
            + HEAD_SIZE * _FACTOR_SUB_BLOCKS * 4
            + HEAD_SIZE * 4
        )
        num_state_wgs = 1 if self.single_state_owner else 2
        in_pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.in_barriers.data_ptr(),
            num_stages=_K2_STAGES,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, num_state_wgs * (_WARP_GROUP_SIZE // 32)),
            tx_count=tx_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        out_pipe = pipeline.PipelineAsync.create(
            barrier_storage=storage.out_barriers.data_ptr(),
            num_stages=self.out_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, num_state_wgs * _WARP_GROUP_SIZE),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, _WARP_GROUP_SIZE),
        )
        cute.arch.sync_threads()

        if wg == cutlass.Int32(0):
            cute.arch.setmaxregister_decrease(_K2_PRODUCER_REGS_V64 if self.single_state_owner else _K2_PRODUCER_REGS_V128)
            in_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, _K2_STAGES)
            out_wait = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.out_stages)
            out_rel = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.out_stages)
            store_pipe = pipeline.PipelineTmaStore.create(
                num_stages=self.out_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            )

            qbar_smem, qbar_gmem = cpasync.tma_partition(
                qbar_atom,
                0,
                cute.make_layout(1),
                cute.group_modes(s_qbar, 0, 2),
                cute.group_modes(cute.local_tile(qbar_tma, (CHUNK_SIZE, HEAD_SIZE), (0, 0, None)), 0, 2),
            )
            ebar_smem, ebar_gmem = cpasync.tma_partition(
                ebar_atom,
                0,
                cute.make_layout(1),
                cute.group_modes(s_ebar, 0, 2),
                cute.group_modes(cute.local_tile(ebar_tma, (CHUNK_SIZE, HEAD_SIZE), (0, 0, None)), 0, 2),
            )
            kt_smem, kt_gmem = cpasync.tma_partition(
                kt_atom,
                0,
                cute.make_layout(1),
                cute.group_modes(s_kt, 0, 2),
                cute.group_modes(cute.local_tile(kt_tma, (HEAD_SIZE, CHUNK_SIZE), (0, 0, None)), 0, 2),
            )
            aqk_smem, aqk_gmem = cpasync.tma_partition(
                aqk_atom,
                0,
                cute.make_layout(1),
                cute.group_modes(s_aqk, 0, 2),
                cute.group_modes(cute.local_tile(aqk_tma, (CHUNK_SIZE, CHUNK_SIZE), (0, 0, None)), 0, 2),
            )
            akk_smem, akk_gmem = cpasync.tma_partition(
                akk_atom,
                0,
                cute.make_layout(1),
                cute.group_modes(s_akk, 0, 2),
                cute.group_modes(cute.local_tile(akk_tma, (CHUNK_SIZE, CHUNK_SIZE), (0, 0, None)), 0, 2),
            )
            gsd_smem, gsd_gmem = cpasync.tma_partition(
                gsd_atom,
                0,
                cute.make_layout(1),
                cute.group_modes(s_gs_delta, 0, 2),
                cute.group_modes(cute.local_tile(gsd_tma, (_FACTOR_SUB_BLOCKS, HEAD_SIZE), (0, 0, None)), 0, 2),
            )
            gam_smem, gam_gmem = cpasync.tma_partition(
                gam_atom,
                0,
                cute.make_layout(1),
                cute.group_modes(s_gamma, 0, 2),
                cute.group_modes(cute.local_tile(gam_tma, (8, 16), (0, 0, None)), 0, 2),
            )

            for step in cutlass.range(seq_chunks + cutlass.Int32(1), unroll=1):
                if step < seq_chunks:
                    if warp_idx == cutlass.Int32(0):
                        g_chunk = chunk_base + step
                        qh_idx = g_chunk * num_q_heads + q_head
                        c_start = seq_start + step * cutlass.Int32(CHUNK_SIZE)
                        v_view = cute.domain_offset((c_start, v_start, cutlass.Int32(0)), v_tma)
                        w_view = cute.domain_offset((c_start, v_start, cutlass.Int32(0)), w_tma)
                        v_tile = cute.zipped_divide(v_view[None, None, v_head], (CHUNK_SIZE, self.value_tile))[
                            ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
                        ]
                        w_tile = cute.zipped_divide(w_view[None, None, v_head], (CHUNK_SIZE, self.value_tile))[
                            ((None, None), (cutlass.Int32(0), cutlass.Int32(0)))
                        ]
                        v_s, v_g_p = cpasync.tma_partition(
                            v_atom,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(s_v[None, None, in_prod.index], 0, 2),
                            cute.group_modes(v_tile, 0, 2),
                        )
                        w_s, w_g_p = cpasync.tma_partition(
                            w_atom,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(s_w[None, None, in_prod.index], 0, 2),
                            cute.group_modes(w_tile, 0, 2),
                        )

                        in_pipe.producer_acquire(in_prod)
                        bar = in_pipe.producer_get_barrier(in_prod)
                        st = in_prod.index
                        cute.copy(qbar_atom, qbar_gmem[(None, qh_idx)], qbar_smem[(None, st)], tma_bar_ptr=bar)
                        cute.copy(ebar_atom, ebar_gmem[(None, qh_idx)], ebar_smem[(None, st)], tma_bar_ptr=bar)
                        cute.copy(kt_atom, kt_gmem[(None, qh_idx)], kt_smem[(None, st)], tma_bar_ptr=bar)
                        cute.copy(aqk_atom, aqk_gmem[(None, qh_idx)], aqk_smem[(None, st)], tma_bar_ptr=bar)
                        cute.copy(akk_atom, akk_gmem[(None, qh_idx)], akk_smem[(None, st)], tma_bar_ptr=bar)
                        cute.copy(gsd_atom, gsd_gmem[(None, qh_idx)], gsd_smem[(None, st)], tma_bar_ptr=bar)
                        cute.copy(gam_atom, gam_gmem[(None, qh_idx)], gam_smem[(None, st)], tma_bar_ptr=bar)
                        cute.copy(v_atom, v_g_p, v_s, tma_bar_ptr=bar)
                        cute.copy(w_atom, w_g_p, w_s, tma_bar_ptr=bar)
                        in_pipe.producer_commit(in_prod)
                        in_prod.advance()

                if step > cutlass.Int32(0):
                    lc = step - cutlass.Int32(1)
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
                        if cutlass.const_expr(self.out_stages == 1):
                            if warp_idx == cutlass.Int32(0):
                                cute.arch.fence_view_async_shared()
                                cute.copy(out_atom, o_smem, o_gmem)
                                store_pipe.producer_commit()
                                store_pipe.producer_tail()
                            cute.arch.barrier(barrier_id=_K2_STORE_BARRIER, number_of_threads=_WARP_GROUP_SIZE)
                            out_pipe.consumer_release(out_rel)
                            out_rel.advance()
                        else:
                            if warp_idx == cutlass.Int32(0):
                                cute.arch.fence_view_async_shared()
                                cute.copy(out_atom, o_smem, o_gmem)
                                store_pipe.producer_commit()
                                if lc > cutlass.Int32(0):
                                    store_pipe.producer_acquire()
                            cute.arch.barrier(barrier_id=_K2_STORE_BARRIER, number_of_threads=_WARP_GROUP_SIZE)
                            if lc > cutlass.Int32(0):
                                out_pipe.consumer_release(out_rel)
                                out_rel.advance()
                            if lc + cutlass.Int32(1) == seq_chunks:
                                if warp_idx == cutlass.Int32(0):
                                    store_pipe.producer_tail()
                                cute.arch.barrier(barrier_id=_K2_STORE_BARRIER, number_of_threads=_WARP_GROUP_SIZE)
                                out_pipe.consumer_release(out_rel)
                                out_rel.advance()
                    else:
                        if cutlass.const_expr(self.out_stages > 1):
                            if warp_idx == cutlass.Int32(0):
                                store_pipe.producer_tail()
                            cute.arch.barrier(barrier_id=_K2_STORE_BARRIER, number_of_threads=_WARP_GROUP_SIZE)
                            if lc > cutlass.Int32(0):
                                out_pipe.consumer_release(out_rel)
                                out_rel.advance()
                        for linear in cutlass.range(tid, valid_t * cutlass.Int32(self.value_tile), _WARP_GROUP_SIZE, unroll=1):
                            lt = linear // self.value_tile
                            vi = linear % self.value_tile
                            output[c_start + lt, v_head, v_start + vi] = s_out[lt, vi, out_wait.index]
                        cute.arch.barrier(barrier_id=_K2_STORE_BARRIER, number_of_threads=_WARP_GROUP_SIZE)
                        out_pipe.consumer_release(out_rel)
                        out_rel.advance()
                    out_wait.advance()

        else:
            cute.arch.setmaxregister_increase(_K2_STATE_REGS_V64 if self.single_state_owner else _K2_STATE_REGS_V128)
            state_slab = wg - cutlass.Int32(1)
            shared_v_start = state_slab * cutlass.Int32(self.state_value_tile)
            state_v_start = v_start + shared_v_start

            state_thr = state_mma.get_slice(tid)
            token_thr = token_mma.get_slice(tid)
            tok64_thr = tok64_mma.get_slice(tid)
            state_coords = state_thr.partition_C(cute.make_identity_tensor((self.state_value_tile, HEAD_SIZE)))
            token_coords = (
                tok64_thr.partition_C(cute.make_identity_tensor((self.state_value_tile, CHUNK_SIZE)))
                if self.single_state_owner
                else token_thr.partition_C(cute.make_identity_tensor((self.state_value_tile, CHUNK_SIZE)))
            )
            state_acc = state_thr.make_fragment_C(state_thr.partition_shape_C((self.state_value_tile, HEAD_SIZE)))

            init_slot = seq
            has_valid_init = cutlass.Boolean(True)
            if cutlass.const_expr(self.has_initial_state and self.use_initial_state_indices):
                init_slot = cutlass.Int32(initial_state_indices[seq])
                has_valid_init = init_slot >= cutlass.Int32(0)
            for base in cutlass.range_constexpr(0, cute.size(state_acc), 4):
                for off in cutlass.range_constexpr(4):
                    elem = base + off
                    vi, ki = state_coords[elem]
                    sv = cutlass.Float32(0.0)
                    if cutlass.const_expr(self.has_initial_state):
                        if has_valid_init:
                            sv = cutlass.Float32(initial_state[init_slot, v_head, state_v_start + vi, ki])
                    state_acc[elem] = sv

            in_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, _K2_STAGES)
            out_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.out_stages)

            for lc in cutlass.range(seq_chunks, unroll=1):
                g_chunk = chunk_base + lc
                c_start = seq_start + lc * cutlass.Int32(CHUNK_SIZE)
                valid_t = cutlass.Int32(CHUNK_SIZE)
                if lc + cutlass.Int32(1) == seq_chunks:
                    valid_t = seq_end - c_start

                # gs_delta and gamma_end arrive asynchronously via TMA in_pipe!

                ready = in_pipe.consumer_try_wait(in_cons)
                in_pipe.consumer_wait(in_cons, ready)
                st = in_cons.index

                q_stage = s_qbar[None, None, st]
                e_stage = s_ebar[None, None, st]
                gsd_stage = s_gs_delta[None, None, st]
                gam_stage = cute.make_tensor(
                    s_gamma[None, None, st].iterator,
                    cute.make_layout((HEAD_SIZE,), stride=(1,)),
                )
                q_blocks = cute.flat_divide(q_stage, (_FACTOR_BLOCK, HEAD_SIZE))
                e_blocks = cute.flat_divide(e_stage, (_FACTOR_BLOCK, HEAD_SIZE))

                if cutlass.const_expr(self.single_state_owner):
                    out_acc = tok64_thr.make_fragment_C(tok64_thr.partition_shape_C((self.state_value_tile, CHUNK_SIZE)))
                    erase_proj = tok64_thr.make_fragment_C(tok64_thr.partition_shape_C((self.state_value_tile, CHUNK_SIZE)))

                    slice_outputs = []
                    slice_erases = []
                    for tb in cutlass.range_constexpr(_FACTOR_SUB_BLOCKS):
                        state_a = cute.make_rmem_tensor_like(
                            _convert_c_layout_to_a_layout(state_acc.layout, token_mma.tv_layout_A.shape[1]),
                            cutlass.BFloat16,
                        )
                        op_view = cute.make_tensor(state_a.iterator, state_acc.layout)
                        for base in cutlass.range_constexpr(0, cute.size(state_acc), 4):
                            _, ki0 = state_coords[base]
                            _, ki1 = state_coords[base + 1]
                            d0 = gsd_stage[tb, ki0]
                            d1 = gsd_stage[tb, ki1]
                            a0 = state_acc[base] * d0
                            a1 = state_acc[base + 1] * d1
                            a2 = state_acc[base + 2] * d0
                            a3 = state_acc[base + 3] * d1
                            state_acc[base] = a0
                            state_acc[base + 1] = a1
                            state_acc[base + 2] = a2
                            state_acc[base + 3] = a3
                            op_view[base] = cutlass.BFloat16(a0)
                            op_view[base + 1] = cutlass.BFloat16(a1)
                            op_view[base + 2] = cutlass.BFloat16(a2)
                            op_view[base + 3] = cutlass.BFloat16(a3)
                        q_b = token_thr.make_fragment_B(token_thr.partition_B(q_blocks[None, None, tb, 0]))
                        e_b = token_thr.make_fragment_B(token_thr.partition_B(e_blocks[None, None, tb, 0]))
                        o_blk = token_thr.make_fragment_C(token_thr.partition_shape_C((self.state_value_tile, _FACTOR_BLOCK)))
                        e_blk = token_thr.make_fragment_C(token_thr.partition_shape_C((self.state_value_tile, _FACTOR_BLOCK)))
                        slice_outputs.append(o_blk)
                        slice_erases.append(e_blk)
                        _fence_register_fragment(state_a)
                        warpgroup.fence()
                        _wgmma_gemm(token_mma, o_blk, state_a, q_b, False)
                        _wgmma_gemm(token_mma, e_blk, state_a, e_b, False)
                        warpgroup.commit_group()
                        if cutlass.const_expr(tb > 0):
                            warpgroup.wait_group(1)
                            prev_o = slice_outputs[tb - 1]
                            prev_e = slice_erases[tb - 1]
                            for ei in cutlass.range_constexpr(8):
                                out_acc[(tb - 1) * 8 + ei] = prev_o[ei] * scale
                                erase_proj[(tb - 1) * 8 + ei] = prev_e[ei]
                    warpgroup.wait_group(0)
                    last_o = slice_outputs[_FACTOR_SUB_BLOCKS - 1]
                    last_e = slice_erases[_FACTOR_SUB_BLOCKS - 1]
                    for ei in cutlass.range_constexpr(8):
                        out_acc[(_FACTOR_SUB_BLOCKS - 1) * 8 + ei] = last_o[ei] * scale
                        erase_proj[(_FACTOR_SUB_BLOCKS - 1) * 8 + ei] = last_e[ei]

                    v_stage = s_v[None, None, st]
                    w_stage = s_w[None, None, st]
                    if valid_t == cutlass.Int32(CHUNK_SIZE):
                        for elem in cutlass.range_constexpr(cute.size(erase_proj)):
                            vi, ti = token_coords[elem]
                            wv = cutlass.Float32(v_stage[ti, shared_v_start + vi]) * cutlass.Float32(
                                w_stage[ti, shared_v_start + vi]
                            )
                            erase_proj[elem] = wv - erase_proj[elem]
                    else:
                        for elem in cutlass.range_constexpr(cute.size(erase_proj)):
                            vi, ti = token_coords[elem]
                            wv = cutlass.Float32(0.0)
                            if ti < valid_t:
                                wv = cutlass.Float32(v_stage[ti, shared_v_start + vi]) * cutlass.Float32(
                                    w_stage[ti, shared_v_start + vi]
                                )
                            erase_proj[elem] = wv - erase_proj[elem]

                    akk_op = tok64_thr.make_fragment_B(tok64_thr.partition_B(s_akk[None, None, st]))
                    res_a = _make_acc_into_op(erase_proj, tok64_mma)
                    val_new = tok64_thr.make_fragment_C(tok64_thr.partition_shape_C((self.state_value_tile, CHUNK_SIZE)))
                    _fence_register_fragment(res_a)
                    _fence_register_fragment(val_new)
                    warpgroup.fence()
                    _wgmma_gemm(tok64_mma, val_new, res_a, akk_op, False)
                    warpgroup.commit_group()

                    # Overlapped with val_new WGMMA (out_acc was ALREADY scaled by scale during slice drain!)
                    for base in cutlass.range_constexpr(0, cute.size(state_acc), 4):
                        _, ki0 = state_coords[base]
                        _, ki1 = state_coords[base + 1]
                        g0 = gam_stage[ki0]
                        g1 = gam_stage[ki1]
                        state_acc[base] = state_acc[base] * g0
                        state_acc[base + 1] = state_acc[base + 1] * g1
                        state_acc[base + 2] = state_acc[base + 2] * g0
                        state_acc[base + 3] = state_acc[base + 3] * g1

                    warpgroup.wait_group(0)
                    aqk_op = tok64_thr.make_fragment_B(tok64_thr.partition_B(s_aqk[None, None, st]))
                    val_new_a = _make_acc_into_op(val_new, tok64_mma)
                    kt_op = state_thr.make_fragment_B(state_thr.partition_B(s_kt[None, None, st]))
                    _fence_register_fragment(val_new_a)
                    _fence_register_fragment(out_acc)
                    _fence_register_fragment(state_acc)
                    warpgroup.fence()
                    _wgmma_gemm(tok64_mma, out_acc, val_new_a, aqk_op, True)
                    warpgroup.commit_group()
                    warpgroup.fence()
                    _wgmma_gemm(state_mma, state_acc, val_new_a, kt_op, True)
                    warpgroup.commit_group()

                    warpgroup.wait_group(1)
                    out_pipe.producer_acquire(out_prod)
                    for elem in cutlass.range_constexpr(cute.size(out_acc)):
                        vi, ti = token_coords[elem]
                        s_out[ti, shared_v_start + vi, out_prod.index] = cutlass.BFloat16(out_acc[elem])
                    cute.arch.fence_proxy("async.shared", space="cta")
                    out_pipe.producer_commit(out_prod)
                    out_prod.advance()
                    warpgroup.wait_group(0)

                else:
                    out_acc = token_thr.make_fragment_C(token_thr.partition_shape_C((self.state_value_tile, CHUNK_SIZE)))
                    erase_proj = token_thr.make_fragment_C(token_thr.partition_shape_C((self.state_value_tile, CHUNK_SIZE)))

                    for tb in cutlass.range_constexpr(_FACTOR_SUB_BLOCKS):
                        state_a = cute.make_rmem_tensor_like(
                            _convert_c_layout_to_a_layout(state_acc.layout, token_mma.tv_layout_A.shape[1]),
                            cutlass.BFloat16,
                        )
                        op_view = cute.make_tensor(state_a.iterator, state_acc.layout)
                        for base in cutlass.range_constexpr(0, cute.size(state_acc), 4):
                            _, ki0 = state_coords[base]
                            _, ki1 = state_coords[base + 1]
                            d0 = gsd_stage[tb, ki0]
                            d1 = gsd_stage[tb, ki1]
                            a0 = state_acc[base] * d0
                            a1 = state_acc[base + 1] * d1
                            a2 = state_acc[base + 2] * d0
                            a3 = state_acc[base + 3] * d1
                            state_acc[base] = a0
                            state_acc[base + 1] = a1
                            state_acc[base + 2] = a2
                            state_acc[base + 3] = a3
                            op_view[base] = cutlass.BFloat16(a0)
                            op_view[base + 1] = cutlass.BFloat16(a1)
                            op_view[base + 2] = cutlass.BFloat16(a2)
                            op_view[base + 3] = cutlass.BFloat16(a3)
                        q_b = token_thr.make_fragment_B(token_thr.partition_B(q_blocks[None, None, tb, 0]))
                        e_b = token_thr.make_fragment_B(token_thr.partition_B(e_blocks[None, None, tb, 0]))
                        o_sub = out_acc[(None, None, tb)]
                        e_sub = erase_proj[(None, None, tb)]
                        o_slice = cute.make_tensor(o_sub.iterator, cute.append(o_sub.layout, cute.make_layout(1)))
                        e_slice = cute.make_tensor(e_sub.iterator, cute.append(e_sub.layout, cute.make_layout(1)))
                        _fence_register_fragment(state_a)
                        warpgroup.fence()
                        _wgmma_gemm(token_mma, o_slice, state_a, q_b, False)
                        _wgmma_gemm(token_mma, e_slice, state_a, e_b, False)
                        warpgroup.commit_group()
                        if tb >= 1:
                            warpgroup.wait_group(1)
                    warpgroup.wait_group(0)

                    v_stage = s_v[None, None, st]
                    w_stage = s_w[None, None, st]
                    # V128 optimized branch
                    if valid_t == cutlass.Int32(CHUNK_SIZE):
                        for elem in cutlass.range_constexpr(cute.size(erase_proj)):
                            vi, ti = token_coords[elem]
                            wv = cutlass.Float32(v_stage[ti, shared_v_start + vi]) * cutlass.Float32(
                                w_stage[ti, shared_v_start + vi]
                            )
                            erase_proj[elem] = wv - erase_proj[elem]
                    else:
                        for elem in cutlass.range_constexpr(cute.size(erase_proj)):
                            vi, ti = token_coords[elem]
                            wv = cutlass.Float32(0.0)
                            if ti < valid_t:
                                wv = cutlass.Float32(v_stage[ti, shared_v_start + vi]) * cutlass.Float32(
                                    w_stage[ti, shared_v_start + vi]
                                )
                            erase_proj[elem] = wv - erase_proj[elem]

                    akk_op = tok64_thr.make_fragment_B(tok64_thr.partition_B(s_akk[None, None, st]))
                    res_a = _make_acc_into_op(erase_proj, token_mma)
                    tok64_c_layout = tok64_thr.make_fragment_C(
                        tok64_thr.partition_shape_C((self.state_value_tile, CHUNK_SIZE))
                    ).layout
                    val_new = cute.make_tensor(erase_proj.iterator, tok64_c_layout)
                    _fence_register_fragment(res_a)
                    _fence_register_fragment(val_new)
                    warpgroup.fence()
                    _wgmma_gemm(tok64_mma, val_new, res_a, akk_op, False)
                    warpgroup.commit_group()

                    for elem in cutlass.range_constexpr(cute.size(out_acc)):
                        out_acc[elem] = out_acc[elem] * scale
                    for base in cutlass.range_constexpr(0, cute.size(state_acc), 4):
                        _, ki0 = state_coords[base]
                        _, ki1 = state_coords[base + 1]
                        g0 = gam_stage[ki0]
                        g1 = gam_stage[ki1]
                        state_acc[base] = state_acc[base] * g0
                        state_acc[base + 1] = state_acc[base + 1] * g1
                        state_acc[base + 2] = state_acc[base + 2] * g0
                        state_acc[base + 3] = state_acc[base + 3] * g1

                    warpgroup.wait_group(0)

                    aqk_op = tok64_thr.make_fragment_B(tok64_thr.partition_B(s_aqk[None, None, st]))
                    val_new_a = _make_acc_into_op(erase_proj, token_mma)
                    out_target = cute.make_tensor(out_acc.iterator, tok64_c_layout)
                    kt_op = state_thr.make_fragment_B(state_thr.partition_B(s_kt[None, None, st]))
                    _fence_register_fragment(val_new_a)
                    _fence_register_fragment(out_target)
                    _fence_register_fragment(state_acc)
                    warpgroup.fence()
                    _wgmma_gemm(tok64_mma, out_target, val_new_a, aqk_op, True)
                    warpgroup.commit_group()
                    warpgroup.fence()
                    _wgmma_gemm(state_mma, state_acc, val_new_a, kt_op, True)
                    warpgroup.commit_group()

                    warpgroup.wait_group(1)
                    out_pipe.producer_acquire(out_prod)
                    for elem in cutlass.range_constexpr(cute.size(out_acc)):
                        vi, ti = token_coords[elem]
                        s_out[ti, shared_v_start + vi, out_prod.index] = cutlass.BFloat16(out_acc[elem])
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
                    for base in cutlass.range_constexpr(0, cute.size(state_acc), 4):
                        for off in cutlass.range_constexpr(4):
                            elem = base + off
                            vi, ki = state_coords[elem]
                            final_state[final_slot, v_head, state_v_start + vi, ki] = state_acc[elem]
