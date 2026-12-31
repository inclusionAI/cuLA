# SPDX-License-Identifier: Apache-2.0

# Modified for dense Relay prefill on SM90. See NOTICE.md.
# Copyright 2025-2026 Ant Group Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Copyright (c) 2026 MoonshotAI
# Licensed under the MIT License.
# Based on MoonshotAI/FlashKDA (https://github.com/MoonshotAI/FlashKDA)

"""Shared launch helpers, CuTe descriptors and register layouts for dense Relay prefill."""

from functools import lru_cache

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.nvgpu.warpgroup import SmemLayoutAtomKind, make_smem_layout_atom
from cutlass.cute.runtime import make_fake_compact_tensor

from cula.ops.kda.sm90._common import movm_t_b16
from cula.ops.kda.sm90.relay.plan import CHUNK, TOKENS, TOTAL_TILES, D


# Key by device as well as pointer. The default stream can have the same handle on different devices.
@lru_cache(maxsize=64)
def _stream_handle(device_index: int, pointer: int) -> cuda_drv.CUstream:
    return cuda_drv.CUstream(pointer)


def current_stream(device: torch.device) -> cuda_drv.CUstream:
    return _stream_handle(device.index, int(torch.cuda.current_stream(device).cuda_stream))


def flat_tensor(dtype):
    """A fresh symbol per contiguous FFI buffer. The plan validates exact shapes."""
    return make_fake_compact_tensor(dtype, (cute.sym_int(),), assumed_align=16)


def token_atom(tensor, op, heads, layout):
    """Expose packed [T, H, D] as [T, D, H] to the TMA copy."""
    view = cute.make_tensor(tensor.iterator, cute.make_layout((TOKENS, D, heads), stride=(heads * D, 1, D)))
    return cpasync.make_tiled_tma_atom(op, view, layout, (CHUNK, D))


def value_layout():
    """One K_INTER stage shared by value loads and output stores."""
    atom = make_smem_layout_atom(SmemLayoutAtomKind.K_INTER, cutlass.BFloat16)
    return cute.tile_to_shape(atom, (CHUNK, D), order=(0, 1))


def matrix_atom(tensor, op, heads, width, planes=1):
    """One contiguous tile per (head, tile), with a second plane for compensated K."""
    smem = cute.make_layout((CHUNK, width), stride=(width, 1))
    layout = cute.make_layout(
        (CHUNK, width, TOTAL_TILES * heads * planes),
        stride=(width, 1, CHUNK * width),
    )
    return cpasync.make_tiled_tma_atom(op, cute.make_tensor(tensor.iterator, layout), smem, (CHUNK, width))


def vector_atom(tensor, heads, size, pitch):
    """The global vectors are packed. The shared beta stage is padded to 64 floats."""
    smem = cute.make_layout((size, 1), stride=(1, pitch))
    layout = cute.make_layout((size, 1, TOTAL_TILES * heads), stride=(1, size, size))
    view = cute.make_tensor(tensor.iterator, layout)
    return cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), view, smem, (size, 1))


def partition_raw_workspace(atom, tensor, smem_tensor):
    """Partition physical K_INTER bytes for a TMA load without applying a second swizzle."""
    g_tile = cute.local_tile(tensor, (CHUNK, D), (None, None, None))
    return cpasync.tma_partition(
        atom,
        0,
        cute.make_layout(1),
        cute.group_modes(smem_tensor, 0, 2),
        cute.group_modes(g_tile, 0, 2),
    )


@cute.jit
def transpose_bf16(src: cute.Tensor, dst: cute.Tensor):
    """Transpose BF16 subtiles in registers for use as MMA operand B."""
    words = cute.recast_tensor(src, dtype=cutlass.Int32)
    transposed = cute.recast_tensor(dst, dtype=cutlass.Int32)
    for i in cutlass.range_constexpr(cute.size(words)):
        transposed[i] = movm_t_b16(cutlass.Int32(words[i]))


@cute.jit
def load_and_decay_state(acc, coords, decay, fragment, operand, k: cutlass.Constexpr[int]):
    """Read the pre-decay state for this MMA slice, then decay its FP32 accumulator."""
    # Each thread owns four fragments, each made of two 8x8 subtiles.
    state_bf16 = cute.make_fragment_like(fragment, cutlass.BFloat16)
    for i in cutlass.range_constexpr(16):
        idx: cutlass.Constexpr[int] = (i // 4) * 32 + k * 4 + (i % 4)
        state_bf16[i] = cutlass.BFloat16(acc[idx])
        acc[idx] = acc[idx] * decay[coords[idx][0]]
    transpose_bf16(state_bf16, operand)
