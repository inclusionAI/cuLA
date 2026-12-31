# SPDX-License-Identifier: Apache-2.0

"""Dense SM90 VK state carry. Fixed head count and sequence depth per compiled kernel."""

from functools import lru_cache

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass.cute.nvgpu import cpasync, warp
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

from cula.ops.kda.sm90.relay._common import current_stream, state_operand

FP32 = cutlass.Float32
BF16 = cutlass.BFloat16


class Carry:
    """Compute S[i+1] = S[i] @ M[i] + B[i] with two buffered maps per CTA.

    Each block owns independent value rows for one head. After each
    update, split the FP32 result again to avoid persistent BF16 rounding.
    """

    def __init__(self, h: int, n: int, transposed: bool) -> None:
        self.transposed = transposed
        self.h = h
        self.n = n
        self.warps = 8
        self.rows = 32 if h == 32 else 16

    @cute.jit
    def __call__(self, s: cute.Tensor, m: cute.Tensor, b: cute.Tensor, out: cute.Tensor, stream: cuda_drv.CUstream):
        atom = warp.MmaF16BF16Op(BF16, FP32, (16, 8, 16))
        mma = cute.make_tiled_mma(atom, atom_layout_mnk=(1, self.warps, 1), permutation_mnk=(16, self.warps * 8, 16))
        self.kernel(s, m, b, out, mma).launch(grid=(self.h, 128 // self.rows, 1), block=(self.warps * 32, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, s: cute.Tensor, m: cute.Tensor, b: cute.Tensor, out: cute.Tensor, mma: cute.TiledMma):
        tid, _, _ = cute.arch.thread_idx()
        h, block, _ = cute.arch.block_idx()
        smem = utils.SmemAllocator()
        # Each CTA updates one stripe of value rows for a single head.
        # Double-buffer the maps so the next transfer overlaps the current product.
        sTransition = smem.allocate_tensor(FP32, cute.make_layout((128, 128, 2), stride=(136, 1, 136 * 128)), 128)
        sBias = smem.allocate_tensor(FP32, cute.make_layout((self.rows, 128, 2), stride=(136, 1, 136 * self.rows)), 128)
        atom_copy = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), FP32, num_bits_per_copy=128
        )
        tl = cute.make_layout((self.warps, 32), stride=(32, 1))
        vl = cute.make_layout((1, 4))
        tiled = cute.make_tiled_copy_tv(atom_copy, tl, vl)
        thr_copy = tiled.get_slice(tid)
        sStateHi = smem.allocate_tensor(BF16, cute.make_layout((self.rows, 128), stride=(136, 1)), 128)
        sStateLo = smem.allocate_tensor(BF16, cute.make_layout((self.rows, 128), stride=(136, 1)), 128)
        thr = mma.get_slice(tid)
        tCsHi = thr.partition_A(sStateHi)
        tCsLo = thr.partition_A(sStateLo)
        transition_coords = thr.partition_B(cute.make_identity_tensor((128, 128)))
        state_coords = thr.partition_C(cute.make_identity_tensor((self.rows, 128)))
        rState = thr.make_fragment_C(mma.partition_shape_C((self.rows, 128)))
        rStateHi = cute.make_fragment_like(tCsHi, BF16)
        rStateLo = cute.make_fragment_like(tCsHi, BF16)
        rTransitionHi = cute.make_fragment_like(transition_coords, BF16)
        rTransitionLo = cute.make_fragment_like(transition_coords, BF16)
        gBiasFirst = cute.local_tile(b[0, h, None, None], tiler=(self.rows, 128), coord=(block, 0))
        cute.copy(tiled, thr_copy.partition_S(gBiasFirst), thr_copy.partition_D(sBias[None, None, 0]))
        cute.copy(tiled, thr_copy.partition_S(m[0, h, None, None]), thr_copy.partition_D(sTransition[None, None, 0]))
        cute.arch.cp_async_commit_group()
        for i in cutlass.range_constexpr(cute.size(rState)):
            row, col = state_coords[i]
            z = s[0, h, self.rows * block + row, col]
            high = state_operand(z)
            sStateHi[row, col] = high
            sStateLo[row, col] = BF16(z - FP32(high))
            out[0, h, self.rows * block + row, col] = z
        for step in cutlass.range(self.n, unroll=2):
            curr = step % 2
            nxt = 1 - curr
            if step + 1 < self.n:
                gBiasNext = cute.local_tile(b[step + 1, h, None, None], tiler=(self.rows, 128), coord=(block, 0))
                cute.copy(tiled, thr_copy.partition_S(gBiasNext), thr_copy.partition_D(sBias[None, None, nxt]))
                cute.copy(
                    tiled, thr_copy.partition_S(m[step + 1, h, None, None]), thr_copy.partition_D(sTransition[None, None, nxt])
                )
            # Commit even on the last iteration so wait_group(1) drains the current map.
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(1)
            cute.arch.barrier()
            for i in cutlass.range_constexpr(cute.size(rTransitionHi)):
                n, k = transition_coords[i]
                val = sTransition[n, k, curr] if cutlass.const_expr(self.transposed) else sTransition[k, n, curr]
                hi = BF16(val)
                rTransitionHi[i] = hi
                rTransitionLo[i] = BF16(val - FP32(hi))
            for i in cutlass.range_constexpr(cute.size(rState)):
                row, col = state_coords[i]
                rState[i] = sBias[row, col, curr]
            for i in cutlass.range_constexpr(cute.size(rStateHi)):
                rStateHi[i] = tCsHi[i]
                rStateLo[i] = tCsLo[i]
            # Add both BF16 cross terms to the bias before the high product.
            cute.gemm(mma, rState, rStateLo, rTransitionHi, rState)
            cute.gemm(mma, rState, rStateHi, rTransitionLo, rState)
            cute.gemm(mma, rState, rStateHi, rTransitionHi, rState)
            cute.arch.barrier()
            for i in cutlass.range_constexpr(cute.size(rState)):
                row, col = state_coords[i]
                high = state_operand(rState[i])
                sStateHi[row, col] = high
                sStateLo[row, col] = BF16(rState[i] - FP32(high))
                out[step + 1, h, self.rows * block + row, col] = rState[i]


@lru_cache(maxsize=64)
def _compile_carry(device, h, n, transposed):
    def fake(z):
        return make_fake_compact_tensor(FP32, (z, h, 128, 128), stride_order=(3, 2, 1, 0), assumed_align=16)

    return cute.compile(
        Carry(h, n, transposed), fake(1), fake(n), fake(n), fake(n + 1), make_fake_stream(), options="--enable-tvm-ffi"
    )


def carry(
    initial: torch.Tensor,
    transition: torch.Tensor,
    bias: torch.Tensor,
    entries: torch.Tensor,
    *,
    transposed: bool = False,
) -> torch.Tensor:
    """Write all segment boundaries, including the input and final state.

    Both map layouts hold FP32 values. The pre-scan supplies M transposed.
    The standalone entry point accepts ordinary M by default.
    """
    tensors = (initial, transition, bias, entries)
    if any(t.dtype != torch.float32 for t in tensors):
        raise TypeError("carry requires FP32 states and maps")
    if not initial.is_cuda or any(t.ndim != 4 for t in tensors):
        raise ValueError("carry requires four-dimensional CUDA tensors")
    n, h = entries.size(0) - 1, entries.size(1)
    if not (
        n >= 1
        and h > 0
        and initial.shape == (1, h, 128, 128)
        and entries.shape == (n + 1, h, 128, 128)
        and transition.shape == bias.shape
        and transition.shape[1:] == entries.shape[1:]
        and transition.size(0) >= n
    ):
        raise ValueError("expected matching VK states and one affine map per segment and head")
    if not all(t.device == initial.device and t.is_contiguous() and t.data_ptr() % 16 == 0 for t in tensors):
        raise ValueError("carry requires contiguous tensors with 16-byte alignment on one device")
    with torch.cuda.device(initial.device):
        fn = _compile_carry(initial.device.index, h, n, transposed)
        fn(initial, transition[:n], bias[:n], entries, current_stream(initial.device))
    return entries
