# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""SM90 context-parallel KDA kernels (intracard prefill & Kimi-CP summaries)."""

__all__ = [
    "compose_affine_summaries_sm90",
    "intracard_prefill",
    "kda_summary_fwd_sm90",
    "kda_summary_bwd_sm90",
]


def __getattr__(name):
    if name == "compose_affine_summaries_sm90":
        from cula.ops.kda.sm90.cp.compose import compose_affine_summaries_sm90

        return compose_affine_summaries_sm90
    if name == "intracard_prefill":
        from cula.ops.kda.sm90.cp.driver import intracard_prefill

        return intracard_prefill
    if name == "kda_summary_fwd_sm90":
        from cula.ops.kda.sm90.cp.summary_fwd import kda_summary_fwd_sm90

        return kda_summary_fwd_sm90
    if name == "kda_summary_bwd_sm90":
        from cula.ops.kda.sm90.cp.summary_bwd import kda_summary_bwd_sm90

        return kda_summary_bwd_sm90
    raise AttributeError(name)
