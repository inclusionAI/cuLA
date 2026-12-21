# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Optional FLA adapter for applications that call chunk KDA forward and backward separately."""

from importlib.metadata import PackageNotFoundError, version

try:
    _version = version("fla-core")
except PackageNotFoundError:
    _version = None

if _version != "0.6.2":
    raise ImportError(
        f"Chunk KDA training requires fla-core==0.6.2 (found {_version or 'no installation'}). "
        "Install the kda-training extra with pip install 'cuda-linear-attention[kda-training]'."
    )

from fla.ops.cp.chunk_delta_h import expand_h0  # noqa: E402
from fla.ops.cp.context import FLACPContext, build_cp_context  # noqa: E402
from fla.ops.kda.chunk_bwd import chunk_kda_bwd  # noqa: E402
from fla.ops.kda.chunk_fwd import chunk_kda_fwd  # noqa: E402

__all__ = ["FLACPContext", "build_cp_context", "chunk_kda_bwd", "chunk_kda_fwd", "expand_h0"]
