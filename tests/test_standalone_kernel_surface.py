# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import cula.kernels.gdn as gdn
import cula.kernels.kda as kda
import cula.kernels.lightning as lightning
from cula.kernels import get_kernel, list_kernels
from cula.ops.kda.index import prepare_chunk_indices, prepare_lens


def test_fla_is_external_only_in_tests_and_triton_is_isolated_to_training():
    package_root = Path(__file__).parents[1] / "cula"
    forbidden: list[tuple[Path, int, str]] = []
    for path in package_root.rglob("*.py"):
        relative = path.relative_to(package_root)
        training = relative.is_relative_to("_vendor/fla") or relative.as_posix() in {
            "kda/_training_intra.py",
            "kda/chunk_bwd.py",
        }
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            for name in names:
                dependency = name.partition(".")[0]
                if dependency == "fla" or (dependency == "triton" and not training):
                    forbidden.append((path.relative_to(package_root), node.lineno, name))
    assert forbidden == []


def test_standalone_imports_leave_training_unloaded():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import cula.kda
from cula.kda import *
from cula.kernels import list_kernels

assert list_kernels()
assert callable(chunk_kda_fwd_intra) and callable(kda_prefill)
assert "chunk_kda" in dir(cula.kda) and "chunk_kda" not in globals()
assert "cula.kda.chunk" not in sys.modules
assert not any(name.startswith("cula._vendor.fla") for name in sys.modules)
""",
        ],
        check=True,
    )


def test_registry_names_are_exported():
    namespaces = {"kda": kda, "lightning": lightning, "gdn": gdn}
    registered_by_family = {family: set() for family in namespaces}
    for spec in list_kernels():
        assert spec.name in namespaces[spec.family].__all__
        assert get_kernel(spec.name) is spec
        registered_by_family[spec.family].add(spec.name)
    for family, namespace in namespaces.items():
        assert registered_by_family[family] == set(namespace.__all__)


def test_registry_filters_are_stable():
    kda_primitives = list_kernels(family="kda", level="primitive")
    assert kda_primitives
    assert all(spec.family == "kda" and spec.level == "primitive" for spec in kda_primitives)
    with pytest.raises(KeyError, match="unknown standalone kernel"):
        get_kernel("not_a_kernel")


def test_prepare_chunk_indices_cpu_contract():
    cu_seqlens = torch.tensor([0, 1, 65, 193], dtype=torch.int32)
    actual = prepare_chunk_indices(cu_seqlens, 64)
    expected = torch.tensor([[0, 0], [1, 0], [2, 0], [2, 1]], dtype=torch.int32)
    assert torch.equal(actual, expected)
    assert torch.equal(prepare_lens(cu_seqlens), torch.tensor([1, 64, 128], dtype=torch.int32))


def test_prepare_chunk_indices_invalidates_cache_after_in_place_update():
    cu_seqlens = torch.tensor([0, 64, 128], dtype=torch.int32)
    first = prepare_chunk_indices(cu_seqlens, 64)

    cu_seqlens[1] = 128
    cu_seqlens[2] = 192
    second = prepare_chunk_indices(cu_seqlens, 64)

    assert first.tolist() == [[0, 0], [1, 0]]
    assert second.tolist() == [[0, 0], [0, 1], [1, 0]]


def test_prepare_chunk_indices_rejects_invalid_metadata():
    for chunk_size in (None, -1, 0, True, 64.0):
        with pytest.raises(ValueError, match="positive"):
            prepare_chunk_indices(torch.tensor([0, 4], dtype=torch.int32), chunk_size)
    with pytest.raises(ValueError, match="one-dimensional"):
        prepare_chunk_indices(torch.zeros((2, 2), dtype=torch.int32), 64)
