# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Private Hopper SM90a GDN2 backend contract and mode vocabulary."""

from __future__ import annotations

from enum import Enum

CHUNK_SIZE = 64
HEAD_SIZE = 128
VALUE_SIZE = 128
THREADS_PER_CTA = 384
MAX_SEQUENCES = 32
SUPPORTED_Q_HEADS = 16
SUPPORTED_V_HEADS = (16, 32, 48, 64)
SUPPORTED_GVA_RATIOS = (1, 2, 3, 4)
SM90_BACKEND_ID = "sm90a_cutedsl_gdn2_prefill_v1"

# Elementwise log-decay lower bound. The blockwise-rebased intra-chunk
# factorization keeps every stored exponent within a 15-token in-block span;
# g >= -5 leaves the largest such exponent (75 nats) a factor ~9e5 below the
# BF16/FP32 overflow boundary (~88.72 nats). See
# docs/gdn2_sm90.md.
SUPPORTED_G_MIN = -5.0

# Supported nvidia-cutlass-dsl range for the Hopper SM90a GDN2 backend.
# Verified on both 4.6.2 and 4.8.1 on H20 SM90a.
CUTLASS_DSL_REQUIREMENT = "nvidia-cutlass-dsl>=4.5.1,<4.9"


class NotSplittableError(ValueError):
    """Intracard CP cannot split the given shape. Subclasses ValueError so
    existing ``except ValueError`` callers keep working."""


class CPMode(Enum):
    """OFF = serial path; AUTO = engage when profitable; FORCE = engage
    whenever splittable, else NotSplittableError."""

    OFF = "off"
    AUTO = "auto"
    FORCE = "force"

    @classmethod
    def parse(cls, value) -> CPMode | None:
        """Public use_intracard_cp value ("auto"/True/False) -> mode.
        None stays None (backend default)."""
        if value is None or isinstance(value, cls):
            return value
        if value is True:
            return cls.FORCE
        if value is False:
            return cls.OFF
        if value == "auto":
            return cls.AUTO
        raise ValueError(
            f'use_intracard_cp must be "auto", True, or False, got {value!r}',
        )


__all__ = [
    "CHUNK_SIZE",
    "CPMode",
    "CUTLASS_DSL_REQUIREMENT",
    "HEAD_SIZE",
    "MAX_SEQUENCES",
    "NotSplittableError",
    "SM90_BACKEND_ID",
    "SUPPORTED_G_MIN",
    "SUPPORTED_GVA_RATIOS",
    "SUPPORTED_Q_HEADS",
    "SUPPORTED_V_HEADS",
    "THREADS_PER_CTA",
    "VALUE_SIZE",
    "get_sm90_gdn2_backend_identity",
]


def get_sm90_gdn2_backend_identity() -> str:
    """Return the stable SM90a GDN2 backend identity."""

    return SM90_BACKEND_ID
