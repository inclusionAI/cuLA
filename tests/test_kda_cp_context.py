# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Packed KDA boundary metadata without a GPU or a distributed runtime."""

import pytest
import torch

from cula._vendor.fla.ops.cp.context import get_cp_cu_seqlens


@pytest.mark.parametrize(
    "offsets",
    [
        [0, 32],  # Full chain.
        [0, 8, 16, 24, 32],  # Every document stays local.
        [0, 8, 28, 32],  # A local rank still owns heads for other ranks.
        [0, 12, 21, 32],  # Different documents cross each end of a rank.
        [0, 8, 8, 20, 32],  # Empty sequence at an aligned boundary.
    ],
)
def test_head_exchange_matches_per_rank_counts(offsets):
    cu = torch.tensor(offsets, dtype=torch.int32)
    local = [get_cp_cu_seqlens(cu, world_size=4, rank=r) for r in range(4)]
    assert all(ctx.head_exchange_counts is None for ctx in local)
    expected = [[ctx.pre_num_ranks for ctx in local], [ctx.post_num_ranks for ctx in local]]
    ctx = get_cp_cu_seqlens(cu, world_size=4, rank=3, head_exchange=True)
    assert ctx.head_exchange_counts.tolist() == expected
    assert ctx.copy_for_backward().head_exchange_counts.tolist() == expected


def test_head_exchange_refreshes_counts_after_repacking():
    cu = torch.tensor([0, 8, 32], dtype=torch.int32)
    ctx = get_cp_cu_seqlens(cu, world_size=4, rank=0, head_exchange=True)
    assert ctx.head_exchange_counts.tolist() == [[0, 0, 1, 2], [0, 2, 1, 0]]
    cu[1] = 20
    ctx = get_cp_cu_seqlens(cu, world_size=4, rank=0, head_exchange=True)
    assert ctx.head_exchange_counts.tolist() == [[0, 1, 2, 1], [2, 1, 1, 0]]
