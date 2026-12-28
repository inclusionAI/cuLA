# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Context-parallel metadata and state helpers for chunk KDA training."""

from cula._vendor.fla.ops.cp.chunk_delta_h import expand_h0
from cula._vendor.fla.ops.cp.context import FLACPContext, build_cp_context
from cula._vendor.fla.ops.utils.index import prepare_chunk_indices

__all__ = ["FLACPContext", "build_cp_context", "expand_h0", "prepare_chunk_indices"]
