# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Private Hopper SM90a GDN prefill backend contract and mode vocabulary."""

from __future__ import annotations

from enum import Enum

CHUNK_SIZE = 64
HEAD_SIZE = 128
VALUE_SIZE = 128
THREADS_PER_CTA = 384
MAX_SEQUENCES = 32
SUPPORTED_GVA_RATIOS = (1, 2, 3, 4)
SM90_BACKEND_ID = "sm90a_cutedsl_gdn_prefill_v1"

# Supported nvidia-cutlass-dsl range for the Hopper SM90a GDN backend.
# Aligned with pyproject.toml and cula.ops._mlir_compat.
CUTLASS_DSL_REQUIREMENT = "nvidia-cutlass-dsl>=4.6.2,<4.9"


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
    "SUPPORTED_GVA_RATIOS",
    "THREADS_PER_CTA",
    "VALUE_SIZE",
    "get_sm90_gdn_prefill_backend_identity",
]


def get_sm90_gdn_prefill_backend_identity() -> str:
    """Return the stable SM90a GDN prefill backend identity."""

    return SM90_BACKEND_ID
