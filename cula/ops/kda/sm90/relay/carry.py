# SPDX-License-Identifier: Apache-2.0

"""Dense SM90 VK state carry. Fixed head count and sequence depth per compiled kernel."""

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass.cute.nvgpu import cpasync, warp
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

from .readout import _get_current_custream

F = cutlass.Float32
BF = cutlass.BFloat16


class Carry:
    """Compute S[i+1] = S[i] @ M[i] + B[i] with two buffered maps per CTA.

    Each block owns independent value rows for one head. After each
    update, split the FP32 result again to avoid persistent BF16 rounding.
    """

    def __init__(self, h, n, transposed):
        self.transposed = transposed
        self.h = h
        self.n = n
        self.warps = 8
        self.rows = 32 if h == 32 else 16

    @cute.jit
    def __call__(self, s: cute.Tensor, m: cute.Tensor, b: cute.Tensor, out: cute.Tensor, stream: cuda.CUstream):
        atom = warp.MmaF16BF16Op(BF, F, (16, 8, 16))
        mma = cute.make_tiled_mma(atom, atom_layout_mnk=(1, self.warps, 1), permutation_mnk=(16, self.warps * 8, 16))
        self.kernel(s, m, b, out, mma).launch(grid=(self.h, 128 // self.rows, 1), block=(self.warps * 32, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, s: cute.Tensor, m: cute.Tensor, b: cute.Tensor, out: cute.Tensor, mma: cute.TiledMma):
        tid, _, _ = cute.arch.thread_idx()
        h, block, _ = cute.arch.block_idx()
        smem = utils.SmemAllocator()
        # Interleave two consecutive affine maps in padded shared memory.
        sm = smem.allocate_tensor(F, cute.make_layout((128, 128, 2), stride=(136, 1, 136 * 128)), 128)
        sb = smem.allocate_tensor(F, cute.make_layout((self.rows, 128, 2), stride=(136, 1, 136 * self.rows)), 128)
        atom_copy = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), F, num_bits_per_copy=128)
        tl = cute.make_layout((self.warps, 32), stride=(32, 1))
        vl = cute.make_layout((1, 4))
        tiled = cute.make_tiled_copy_tv(atom_copy, tl, vl)
        tx = tiled.get_slice(tid)
        tmp = smem.allocate_tensor(BF, cute.make_layout((self.rows, 128), stride=(136, 1)), 128)
        residual = smem.allocate_tensor(BF, cute.make_layout((self.rows, 128), stride=(136, 1)), 128)
        thr = mma.get_slice(tid)
        ca = thr.partition_A(tmp)
        lo = thr.partition_A(residual)
        cb = thr.partition_B(cute.make_identity_tensor((128, 128)))
        cc = thr.partition_C(cute.make_identity_tensor((self.rows, 128)))
        tC = thr.make_fragment_C(mma.partition_shape_C((self.rows, 128)))
        aH = cute.make_fragment_like(ca, BF)
        aL = cute.make_fragment_like(ca, BF)
        bH = cute.make_fragment_like(cb, BF)
        bL = cute.make_fragment_like(cb, BF)
        gb0 = cute.local_tile(b[0, h, None, None], tiler=(self.rows, 128), coord=(block, 0))
        cute.copy(tiled, tx.partition_S(gb0), tx.partition_D(sb[None, None, 0]))
        cute.copy(tiled, tx.partition_S(m[0, h, None, None]), tx.partition_D(sm[None, None, 0]))
        cute.arch.cp_async_commit_group()
        for i in cutlass.range_constexpr(cute.size(tC)):
            row, col = cc[i]
            z = s[0, h, self.rows * block + row, col]
            tmp[row, col] = BF(z)
            residual[row, col] = BF(z - F(BF(z)))
            out[0, h, self.rows * block + row, col] = z
        for step in cutlass.range(self.n, unroll=2):
            curr = step % 2
            nxt = 1 - curr
            if step + 1 < self.n:
                gb1 = cute.local_tile(b[step + 1, h, None, None], tiler=(self.rows, 128), coord=(block, 0))
                cute.copy(tiled, tx.partition_S(gb1), tx.partition_D(sb[None, None, nxt]))
                cute.copy(tiled, tx.partition_S(m[step + 1, h, None, None]), tx.partition_D(sm[None, None, nxt]))
            # Commit even on the last iteration so wait_group(1) drains the current map.
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(1)
            cute.arch.barrier()
            for i in cutlass.range_constexpr(cute.size(bH)):
                n, k = cb[i]
                val = sm[n, k, curr] if cutlass.const_expr(self.transposed) else sm[k, n, curr]
                hi = BF(val)
                bH[i] = hi
                bL[i] = BF(val - F(hi))
            for i in cutlass.range_constexpr(cute.size(tC)):
                row, col = cc[i]
                tC[i] = sb[row, col, curr]
            for i in cutlass.range_constexpr(cute.size(aH)):
                aH[i] = ca[i]
                aL[i] = lo[i]
            # Preserve the original three-term BF16 correction order.
            cute.gemm(mma, tC, aL, bH, tC)
            cute.gemm(mma, tC, aH, bL, tC)
            cute.gemm(mma, tC, aH, bH, tC)
            cute.arch.barrier()
            for i in cutlass.range_constexpr(cute.size(tC)):
                row, col = cc[i]
                tmp[row, col] = BF(tC[i])
                residual[row, col] = BF(tC[i] - F(BF(tC[i])))
                out[step + 1, h, self.rows * block + row, col] = tC[i]


@functools.lru_cache(maxsize=64)
def _compile_carry(device, h, n, transposed):
    def fake(z):
        return make_fake_compact_tensor(F, (z, h, 128, 128), stride_order=(3, 2, 1, 0), assumed_align=16)

    return cute.compile(
        Carry(h, n, transposed), fake(1), fake(n), fake(n), fake(n + 1), make_fake_stream(), options="--enable-tvm-ffi"
    )


def carry(initial, transition, bias, entries, *, transposed=False):
    """Write all segment boundaries, including the input and final state.

    Both map layouts hold FP32 values. The pre-scan supplies M transposed.
    The standalone entry point accepts ordinary M by default.
    """
    n, h = entries.size(0) - 1, entries.size(1)
    assert n >= 1 and h > 0
    assert (
        initial.shape == (1, h, 128, 128)
        and entries.shape == (n + 1, h, 128, 128)
        and transition.shape == bias.shape
        and transition.shape[1:] == entries.shape[1:]
        and transition.size(0) >= n
    )
    assert all(
        t.device == initial.device and t.dtype == torch.float32 and t.is_contiguous() and t.data_ptr() % 16 == 0
        for t in (initial, transition, bias, entries)
    )
    with torch.cuda.device(initial.device):
        fn = _compile_carry(initial.device.index, h, n, transposed)
        fn(initial, transition[:n], bias[:n], entries, _get_current_custream(initial.device))
    return entries
