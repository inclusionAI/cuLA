# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Byte-bounds helpers for checking tensor aliasing before kernel launch."""

from __future__ import annotations

import torch


def _tensor_byte_bounds(t: torch.Tensor) -> tuple[int, int]:
    """Return the half-open byte interval spanned by ``t``'s elements.

    Uses shape/stride extents rather than ``numel * element_size`` so packed
    strided views (for example q/k/v slices of a packed QKV buffer) report
    their true footprint.
    """
    if t.numel() == 0:
        ptr = t.data_ptr()
        return ptr, ptr
    esz = t.element_size()
    min_off = 0
    max_off = 0
    for size, stride in zip(t.shape, t.stride()):
        if size <= 1:
            continue
        ext = (size - 1) * stride
        if ext < 0:
            min_off += ext
        else:
            max_off += ext
    base = t.data_ptr()
    return base + min_off * esz, base + max_off * esz + esz


def _overlaps(a: torch.Tensor, b: torch.Tensor) -> bool:
    a_lo, a_hi = _tensor_byte_bounds(a)
    b_lo, b_hi = _tensor_byte_bounds(b)
    return a_lo < b_hi and b_lo < a_hi


def _check_alignment(tensors) -> None:
    """Compiled CuTe kernels assume 16-byte-aligned tensor bases."""
    for name, tensor in tensors:
        if tensor.data_ptr() % 16 != 0:
            raise ValueError(f"{name} data pointer must be 16-byte aligned")


def _is_exact_inplace_view(out: torch.Tensor, other: torch.Tensor) -> bool:
    """True iff ``out`` and ``other`` map every logical index to the same element."""
    if out.data_ptr() != other.data_ptr() or out.dtype != other.dtype or out.shape != other.shape:
        return False
    return all(out.stride(d) == other.stride(d) for d in range(out.ndim) if out.shape[d] > 1)


def _check_out_v_alias(out: torch.Tensor, v: torch.Tensor) -> None:
    if _overlaps(out, v) and not _is_exact_inplace_view(out, v):
        raise ValueError("out must not overlap v unless it aliases v exactly (in-place update)")


def _check_disjoint(a: torch.Tensor, a_name: str, b: torch.Tensor, b_name: str) -> None:
    if _overlaps(a, b):
        raise ValueError(f"{a_name} must not overlap {b_name}")


def _validate_decode_aliases(q, k, v, s, out, decay_scales, s_offsets) -> None:
    if _overlaps(out, q) or _overlaps(out, k):
        raise ValueError("out must not overlap q or k")
    _check_out_v_alias(out, v)
    destinations = (("out", out), ("s", s))
    sources = (
        ("q", q),
        ("k", k),
        ("v", v),
        ("s", s),
        ("decay_scales", decay_scales),
        ("s_offsets", s_offsets),
    )
    for dname, dst in destinations:
        for sname, src in sources:
            if dname == sname:
                continue
            if dname == "out" and sname in ("q", "k", "v"):
                continue
            _check_disjoint(dst, dname, src, sname)
