# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from setuptools import find_packages

from cula.ops.lightning import prefill as dispatch

REPO_ROOT = Path(__file__).resolve().parents[1]
SM90_PATH = REPO_ROOT / "cula/ops/lightning/prefill_sm90.py"
DISPATCH_PATH = REPO_ROOT / "cula/ops/lightning/prefill.py"
PUBLIC_INIT_PATH = REPO_ROOT / "cula/lightning/__init__.py"
SM80_PATH = REPO_ROOT / "cula/ops/lightning/prefill_sm80.py"
SM80_KERNEL_PATH = REPO_ROOT / "cula/ops/lightning/sm80/prefill_kernel.py"


def _parse(path: Path) -> tuple[str, ast.Module]:
    source = path.read_text(encoding="utf-8")
    return source, ast.parse(source, filename=str(path))


def _function(tree: ast.Module, name: str) -> ast.FunctionDef:
    return next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)


def test_sm90_dispatch_imports_only_the_selected_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    imports: list[str] = []
    identity_calls: list[dict] = []

    def identity(**kwargs):
        identity_calls.append(kwargs)
        return "sm90-exact"

    sm90 = SimpleNamespace(get_sm90_lightning_attn_prefill_backend_identity=identity)

    monkeypatch.setattr(dispatch, "_device_capability", lambda _: (9, 0))

    def import_module(name: str):
        imports.append(name)
        if name != "cula.ops.lightning.prefill_sm90":
            raise AssertionError(f"unexpected fallback import: {name}")
        return sm90

    monkeypatch.setattr(dispatch.importlib, "import_module", import_module)
    backend, module = dispatch._backend_module(torch.device("cuda:0"))

    assert backend == "sm90"
    assert module is sm90
    assert imports == ["cula.ops.lightning.prefill_sm90"]
    assert dispatch.get_lightning_attn_prefill_backend_identity(torch.device("cuda:0")) == "sm90-exact"
    assert identity_calls == [{"varlen": False, "persistent": False}]


@pytest.mark.parametrize("capability", [(10, 0), (10, 3)])
def test_blackwell_dispatch_remains_the_existing_sm100_module(
    monkeypatch: pytest.MonkeyPatch,
    capability: tuple[int, int],
) -> None:
    sm100 = object()
    imports: list[str] = []
    monkeypatch.setattr(dispatch, "_device_capability", lambda _: capability)

    def import_module(name: str):
        imports.append(name)
        assert name == "cula.ops.lightning.prefill_sm100"
        return sm100

    monkeypatch.setattr(dispatch.importlib, "import_module", import_module)
    backend, module = dispatch._backend_module(torch.device("cuda:0"))

    assert (backend, module) == ("sm100", sm100)
    assert imports == ["cula.ops.lightning.prefill_sm100"]


def test_backend_identity_reports_the_selected_execution_variant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dispatch, "_backend_module", lambda _: ("sm100", object()))
    device = torch.device("cuda:0")

    assert dispatch.get_lightning_attn_prefill_backend_identity(device) == dispatch.SM100_FIXED_BACKEND_IDENTITY
    assert (
        dispatch.get_lightning_attn_prefill_backend_identity(device, varlen=True)
        == dispatch.SM100_VARLEN_PERSISTENT_BACKEND_IDENTITY
    )
    assert (
        dispatch.get_lightning_attn_prefill_backend_identity(
            device,
            varlen=True,
            persistent=False,
        )
        == dispatch.SM100_VARLEN_NONPERSISTENT_BACKEND_IDENTITY
    )


def test_sm90_backend_identity_resolves_default_and_explicit_scheduler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict] = []

    def identity(**kwargs):
        calls.append(kwargs)
        return "sm90-exact"

    module = SimpleNamespace(get_sm90_lightning_attn_prefill_backend_identity=identity)
    monkeypatch.setattr(dispatch, "_backend_module", lambda _: ("sm90", module))
    device = torch.device("cuda:0")

    for persistent in (None, True, False):
        assert (
            dispatch.get_lightning_attn_prefill_backend_identity(
                device,
                varlen=True,
                persistent=persistent,
            )
            == "sm90-exact"
        )

    assert calls == [
        {"varlen": True, "persistent": False},
        {"varlen": True, "persistent": True},
        {"varlen": True, "persistent": False},
    ]


@pytest.mark.parametrize(
    ("backend", "persistent", "expected"),
    [
        ("sm90", None, False),
        ("sm100", None, True),
        ("sm90", True, True),
        ("sm100", False, False),
    ],
)
def test_packed_dispatch_resolves_architecture_policy(
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    persistent: bool | None,
    expected: bool,
) -> None:
    calls: list[dict] = []

    def varlen(*args, **kwargs):
        calls.append(kwargs)
        return "output", "state"

    module = SimpleNamespace(lightning_attn_fwd_varlen=varlen)
    monkeypatch.setattr(dispatch, "_backend_module", lambda _: (backend, module))
    q = torch.empty(1, 2, 2, 128, device="meta", dtype=torch.bfloat16)
    k = torch.empty_like(q)
    v = torch.empty(1, 2, 2, 128, device="meta", dtype=torch.bfloat16)
    decay = torch.empty(2, device="meta", dtype=torch.float32)
    cu = torch.empty(3, device="meta", dtype=torch.int32)

    assert dispatch.lightning_attn_fwd_varlen(q, k, v, decay, cu, persistent=persistent) == ("output", "state")
    assert calls == [
        {
            "scale": 1.0,
            "state_pool": None,
            "initial_state_indices": None,
            "chunk_size": 64,
            "persistent": expected,
        }
    ]


@pytest.mark.parametrize("persistent", [0, 1, "persistent", object()])
def test_packed_dispatch_rejects_invalid_scheduler_policy(
    monkeypatch: pytest.MonkeyPatch,
    persistent: object,
) -> None:
    module = SimpleNamespace(lightning_attn_fwd_varlen=lambda *_args, **_kwargs: pytest.fail("unexpected launch"))
    monkeypatch.setattr(dispatch, "_backend_module", lambda _: ("sm90", module))
    q = torch.empty(1, 2, 2, 128, device="meta", dtype=torch.bfloat16)
    k = torch.empty_like(q)
    v = torch.empty(1, 2, 2, 128, device="meta", dtype=torch.bfloat16)
    decay = torch.empty(2, device="meta", dtype=torch.float32)
    cu = torch.empty(3, device="meta", dtype=torch.int32)

    with pytest.raises(TypeError, match="persistent must be boolean or None"):
        dispatch.lightning_attn_fwd_varlen(q, k, v, decay, cu, persistent=persistent)


def test_unsupported_device_is_a_hard_error_before_backend_import(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dispatch, "_device_capability", lambda _: (7, 0))
    monkeypatch.setattr(
        dispatch.importlib,
        "import_module",
        lambda name: pytest.fail(f"unsupported dispatch imported {name}"),
    )

    with pytest.raises(RuntimeError, match="supports SM80, SM90, SM100, and SM103"):
        dispatch._backend_module(torch.device("cuda:0"))
    with pytest.raises(ValueError, match="requires a CUDA device"):
        dispatch._backend_module(torch.device("cpu"))


def test_public_functions_delegate_with_all_semantic_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, tuple, dict]] = []

    def fixed(*args, **kwargs):
        calls.append(("fixed", args, kwargs))
        return "fixed-output", None

    def varlen(*args, **kwargs):
        calls.append(("varlen", args, kwargs))
        return "varlen-output", "state-pool"

    module = SimpleNamespace(lightning_attn_fwd=fixed, lightning_attn_fwd_varlen=varlen)
    monkeypatch.setattr(dispatch, "_backend_module", lambda _: ("sm90", module))
    q = torch.empty(1, 2, 2, 128, device="meta", dtype=torch.bfloat16)
    k = torch.empty_like(q)
    v = torch.empty(1, 2, 4, 128, device="meta", dtype=torch.bfloat16)
    decay = torch.empty(4, device="meta", dtype=torch.float32)
    cu = torch.empty(3, device="meta", dtype=torch.int32)
    state = torch.empty(2, 4, 128, 128, device="meta", dtype=torch.float32)
    indices = torch.empty(2, device="meta", dtype=torch.int32)

    assert dispatch.lightning_attn_fwd(
        q,
        k,
        v,
        decay,
        scale=0.75,
        initial_state=state,
        output_final_state=True,
        chunk_size=64,
    ) == ("fixed-output", None)
    assert dispatch.lightning_attn_fwd_varlen(
        q,
        k,
        v,
        decay,
        cu,
        scale=0.5,
        state_pool=state,
        initial_state_indices=indices,
        chunk_size=64,
        persistent=False,
    ) == ("varlen-output", "state-pool")

    assert calls[0][2] == {
        "scale": 0.75,
        "initial_state": state,
        "output_final_state": True,
        "chunk_size": 64,
    }
    assert calls[1][2] == {
        "scale": 0.5,
        "state_pool": state,
        "initial_state_indices": indices,
        "chunk_size": 64,
        "persistent": False,
    }


def test_sm90_public_wrapper_has_direct_tvm_ffi_and_exact_cache_keys() -> None:
    source, tree = _parse(SM90_PATH)
    compile(source, str(SM90_PATH), "exec")
    fixed_compile = ast.unparse(_function(tree, "_compile_fixed_variant"))
    packed_compile = ast.unparse(_function(tree, "_compile_varlen_variant"))
    fixed_cache = ast.unparse(_function(tree, "_get_compiled_fixed_variant"))
    packed_cache = ast.unparse(_function(tree, "_get_compiled_varlen_variant"))

    assert fixed_compile.count("cute.EnableTVMFFI(True)") == 1
    assert packed_compile.count("cute.EnableTVMFFI(True)") == 1
    assert fixed_compile.count("make_fake_stream(use_tvm_ffi_env_stream=True)") == 1
    assert packed_compile.count("make_fake_stream(use_tvm_ffi_env_stream=True)") == 1
    assert "scale" not in fixed_cache
    assert "scale" not in packed_cache
    assert "key = (qk_heads, value_heads, decay_heads, has_initial_state, output_final_state)" in fixed_cache
    assert "key = (qk_heads, value_heads, decay_heads, persistent)" in packed_cache
    assert "cute.sym_int()" in fixed_compile
    assert "cute.sym_int()" in packed_compile


def test_sm80_generated_state_indices_specialization_is_wired() -> None:
    _, wrapper_tree = _parse(SM80_PATH)
    kernel_source, _ = _parse(SM80_KERNEL_PATH)
    compile_variant = ast.unparse(_function(wrapper_tree, "_compile_variant"))
    varlen = ast.unparse(_function(wrapper_tree, "lightning_attn_fwd_varlen"))
    fixed = ast.unparse(_function(wrapper_tree, "lightning_attn_fwd"))

    assert "generated_state_indices: bool" in compile_variant
    assert "generated_state_indices=generated_state_indices" in compile_variant
    assert "generated_state_indices = initial_state_indices is None" in varlen
    assert varlen.index("generated_state_indices = initial_state_indices is None") < varlen.index(
        "if initial_state_indices is None:"
    )
    assert "state_pool.shape[0], generated_state_indices" in varlen
    assert "output_final_state, False, None, None, False" in fixed
    assert "generated_state_indices: bool = False" in kernel_source
    assert "if generated_state_indices and not is_varlen:" in kernel_source
    assert "if cutlass.const_expr(not self.generated_state_indices):" in kernel_source
    assert kernel_source.index("if cutlass.const_expr(not self.generated_state_indices):") < kernel_source.index(
        "initial_state_indices[prev] == raw_state_idx"
    )
    assert "prev_bos = cu_seqlens[prev]" in kernel_source
    assert "prev_eos = cu_seqlens[prev + cutlass.Int32(1)]" in kernel_source
    assert "if overlap == cutlass.Int32(0):" in kernel_source


def test_sm90_public_metadata_validation_precedes_compile_and_launch() -> None:
    _, tree = _parse(SM90_PATH)
    fixed = ast.unparse(_function(tree, "lightning_attn_fwd"))
    packed = ast.unparse(_function(tree, "lightning_attn_fwd_varlen"))
    packed_validation = ast.unparse(_function(tree, "_validate_varlen_inputs"))

    assert fixed.index("_require_chunk_size(chunk_size)") < fixed.index("_get_compiled_fixed_variant")
    assert fixed.index("_validate_fixed_inputs") < fixed.index("_get_compiled_fixed_variant")
    assert "if not isinstance(output_final_state, bool)" in fixed
    assert packed.index("_require_chunk_size(chunk_size)") < packed.index("_get_compiled_varlen_variant")
    assert packed.index("_validate_varlen_inputs") < packed.index("_get_compiled_varlen_variant")
    assert "if not isinstance(persistent, bool)" in packed
    assert "torch.arange(N, dtype=torch.int32, device=Q.device)" in packed
    assert "initial_state_indices is None and state_pool.shape[0] < N" in packed_validation
    assert "state_pool must contain at least N slots" in packed_validation


def test_public_default_path_has_no_dispatcher_visible_host_sync() -> None:
    dispatch_source, _ = _parse(DISPATCH_PATH)
    sm90_source, _ = _parse(SM90_PATH)
    combined = dispatch_source + "\n" + sm90_source

    for forbidden in (
        ".item(",
        ".cpu(",
        "torch.cuda.synchronize",
        "from_dlpack",
        "current_stream",
    ):
        assert forbidden not in combined
    assert "compiled(\n        Q," in sm90_source
    assert "torch.cuda.get_device_capability(device)" in dispatch_source


def test_public_import_and_package_discovery_cover_sm90_without_eager_kernel_import() -> None:
    public_source = PUBLIC_INIT_PATH.read_text(encoding="utf-8")
    packages = find_packages(include=["cula", "cula.*"])

    assert "from cula.ops.lightning.prefill import" in public_source
    assert "LinearAttentionChunkwiseDecayModule" in public_source
    assert "get_lightning_attn_prefill_backend_identity" in public_source
    assert "from cula.ops.lightning.prefill_sm100 import (" not in public_source
    assert "_LAZY_EXPORTS" in public_source
    assert "cula.ops.lightning.sm90" in packages
    assert dispatch.lightning_attn_fwd.__module__ == "cula.ops.lightning.prefill"


def test_chunkwise_decay_module_delegates_fixed_and_varlen(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def fixed(*args, **kwargs):
        calls.append(("fixed", args, kwargs))
        return "fixed-output", "fixed-state"

    def varlen(*args, **kwargs):
        calls.append(("varlen", args, kwargs))
        return "varlen-output", "state-pool"

    monkeypatch.setattr(dispatch, "lightning_attn_fwd", fixed)
    monkeypatch.setattr(dispatch, "lightning_attn_fwd_varlen", varlen)
    q = torch.empty(1, 2, 2, 128, device="meta", dtype=torch.bfloat16)
    k = torch.empty_like(q)
    v = torch.empty(1, 2, 4, 128, device="meta", dtype=torch.bfloat16)
    decay = torch.empty(4, device="meta", dtype=torch.float32)
    init = torch.empty(1, 4, 128, 128, device="meta", dtype=torch.float32)
    cu = torch.empty(3, device="meta", dtype=torch.int32)
    pool = torch.empty(4, 4, 128, 128, device="meta", dtype=torch.float32)
    indices = torch.empty(2, device="meta", dtype=torch.int32)

    fixed_module = dispatch.LinearAttentionChunkwiseDecayModule(
        H=2, HV=4, scale=0.7, has_initial_state=True, output_final_state=True
    )
    assert fixed_module(q, k, v, decay, initial_state=init) == ("fixed-output", "fixed-state")
    assert calls[0][0] == "fixed"
    assert calls[0][2] == {
        "scale": 0.7,
        "initial_state": init,
        "output_final_state": True,
        "chunk_size": 64,
    }

    varlen_module = dispatch.LinearAttentionChunkwiseDecayModule(H=2, HV=4, scale=0.5, is_varlen=True, persistent=False)
    assert varlen_module(q, k, v, decay, cu_seqlens=cu, state_pool=pool, initial_state_indices=indices) == (
        "varlen-output",
        "state-pool",
    )
    assert calls[1][0] == "varlen"
    assert calls[1][2] == {
        "scale": 0.5,
        "state_pool": pool,
        "initial_state_indices": indices,
        "chunk_size": 64,
        "persistent": False,
    }


def test_chunkwise_decay_module_validates_configuration_and_runtime_modes() -> None:
    with pytest.raises(ValueError, match="K and V"):
        dispatch.LinearAttentionChunkwiseDecayModule(K=64)
    with pytest.raises(ValueError, match="HV"):
        dispatch.LinearAttentionChunkwiseDecayModule(H=2, HV=3)
    with pytest.raises(ValueError, match="positive integer"):
        dispatch.LinearAttentionChunkwiseDecayModule(chunk_size=0)
    with pytest.raises(ValueError, match="requires chunk_size=64"):
        dispatch.LinearAttentionChunkwiseDecayModule(chunk_size=32)
    with pytest.raises(ValueError, match="scale must be a finite Python number"):
        dispatch.LinearAttentionChunkwiseDecayModule(scale=float("inf"))

    q = torch.empty(1, 2, 2, 128, device="meta", dtype=torch.bfloat16)
    k = torch.empty_like(q)
    v = torch.empty(1, 2, 4, 128, device="meta", dtype=torch.bfloat16)
    decay = torch.empty(4, device="meta", dtype=torch.float32)
    module = dispatch.LinearAttentionChunkwiseDecayModule(H=2, HV=4)
    with pytest.raises(ValueError, match="Q head geometry"):
        q_bad = torch.empty(1, 2, 1, 128, device="meta", dtype=torch.bfloat16)
        module(q_bad, torch.empty_like(q_bad), v, decay)
    with pytest.raises(ValueError, match="requires cu_seqlens"):
        dispatch.LinearAttentionChunkwiseDecayModule(H=2, HV=4, is_varlen=True)(q, k, v, decay)
    with pytest.raises(ValueError, match="does not accept cu_seqlens"):
        module(q, k, v, decay, cu_seqlens=torch.empty(3, device="meta", dtype=torch.int32))
    with pytest.raises(ValueError, match="initial_state presence"):
        module(q, k, v, decay, initial_state=torch.empty(1, 4, 128, 128, device="meta", dtype=torch.float32))


def test_packed_state_capacity_index_and_bounds_checked_before_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    def backend(*_args, **_kwargs):
        pytest.fail("invalid packed state metadata reached the backend")

    module = SimpleNamespace(lightning_attn_fwd_varlen=backend)
    monkeypatch.setattr(dispatch, "_backend_module", lambda _: ("sm100", module))
    q = torch.empty(1, 128, 2, 128, device="meta", dtype=torch.bfloat16)
    k = torch.empty_like(q)
    v = torch.empty(1, 128, 4, 128, device="meta", dtype=torch.bfloat16)
    decay = torch.empty(4, device="meta", dtype=torch.float32)
    cu = torch.empty(3, device="meta", dtype=torch.int32)

    with pytest.raises(ValueError, match="at least N slots"):
        dispatch.lightning_attn_fwd_varlen(
            q, k, v, decay, cu, state_pool=torch.empty(1, 4, 128, 128, device="meta", dtype=torch.float32)
        )
    with pytest.raises(ValueError, match=r"shape \(2,\)"):
        dispatch.lightning_attn_fwd_varlen(
            q,
            k,
            v,
            decay,
            cu,
            state_pool=torch.empty(2, 4, 128, 128, device="meta", dtype=torch.float32),
            initial_state_indices=torch.empty(1, device="meta", dtype=torch.int32),
        )
    from cula.ops.lightning import prefill_sm100

    with pytest.raises(ValueError, match=r"must be in \[0, 2\)"):
        prefill_sm100.lightning_attn_fwd_varlen(
            q,
            k,
            v,
            decay,
            cu,
            state_pool=torch.empty(2, 4, 128, 128, device="meta", dtype=torch.float32),
            initial_state_indices=torch.tensor([0, 2], dtype=torch.int32),
        )


@pytest.mark.parametrize("path", ["fixed", "varlen"])
def test_fast_math_selection_is_forwarded_or_rejected(monkeypatch: pytest.MonkeyPatch, path: str) -> None:
    calls: list[dict] = []

    def fixed(*args, **kwargs):
        calls.append(kwargs)
        return "o", None

    def varlen(*args, **kwargs):
        calls.append(kwargs)
        return "o", "state"

    q = torch.empty(1, 2, 2, 128, device="meta", dtype=torch.bfloat16)
    k = torch.empty_like(q)
    v = torch.empty_like(q)
    decay = torch.empty(2, device="meta", dtype=torch.float32)
    cu = torch.empty(3, device="meta", dtype=torch.int32)

    def call(backend: str, *, use_fast_math) -> None:
        module = SimpleNamespace(lightning_attn_fwd=fixed, lightning_attn_fwd_varlen=varlen)
        monkeypatch.setattr(dispatch, "_backend_module", lambda _: (backend, module))
        if path == "fixed":
            dispatch.lightning_attn_fwd(q, k, v, decay, use_fast_math=use_fast_math)
        else:
            dispatch.lightning_attn_fwd_varlen(q, k, v, decay, cu, use_fast_math=use_fast_math)

    call("sm100", use_fast_math=False)
    assert calls[-1]["use_fast_math"] is False
    call("sm90", use_fast_math=False)
    assert "use_fast_math" not in calls[-1]
    with pytest.raises(ValueError, match="does not support use_fast_math=True"):
        call("sm90", use_fast_math=True)


def test_public_chunkwise_decay_preserves_lazy_sm100_cute_entrypoint() -> None:
    import importlib
    import inspect

    import cula.lightning as public

    sm100 = importlib.import_module("cula.ops.lightning.prefill_sm100")
    assert public.LinearAttentionChunkwiseDecay is sm100.LinearAttentionChunkwiseDecay
    assert public.LinearAttentionChunkwiseDecayModule is dispatch.LinearAttentionChunkwiseDecayModule
    params = list(inspect.signature(public.LinearAttentionChunkwiseDecay.__call__).parameters)
    assert params[:4] == ["self", "q_in", "k_in", "v_in"]
    assert "workspace_in" in params and "stream" in params


def test_packed_state_validation_accepts_int64_indices():
    from cula.ops.lightning._state_indices import sanitize_state_indices

    idx = torch.tensor([2, 0, 2, -1, 4], dtype=torch.int64)
    safe = sanitize_state_indices(idx, 3, torch.device("cpu"))
    assert safe.dtype == torch.int32
    assert safe.tolist() == [2, 0, -1, -1, -1]


def test_packed_dispatch_accepts_int64_indices_for_sm100(monkeypatch: pytest.MonkeyPatch):
    calls = []

    def backend(*args, **kwargs):
        calls.append(kwargs)
        return "o", "state"

    module = SimpleNamespace(lightning_attn_fwd_varlen=backend)
    monkeypatch.setattr(dispatch, "_backend_module", lambda _: ("sm100", module))
    q = torch.empty(1, 128, 2, 128, device="meta", dtype=torch.bfloat16)
    k = torch.empty_like(q)
    v = torch.empty(1, 128, 4, 128, device="meta", dtype=torch.bfloat16)
    decay = torch.empty(4, device="meta", dtype=torch.float32)
    cu = torch.empty(3, device="meta", dtype=torch.int32)
    pool = torch.empty(2, 4, 128, 128, device="meta", dtype=torch.float32)
    indices = torch.empty(2, device="meta", dtype=torch.int64)
    assert dispatch.lightning_attn_fwd_varlen(q, k, v, decay, cu, state_pool=pool, initial_state_indices=indices) == (
        "o",
        "state",
    )
    assert calls[-1]["initial_state_indices"] is indices


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_state_index_sanitizer_is_capture_safe_and_rechecks_replay():
    from cula.ops.lightning._state_indices import sanitize_state_indices

    device = torch.device("cuda")
    indices = torch.tensor([1, 0], dtype=torch.int32, device=device)
    sanitize_state_indices(indices, 2, device)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        safe = sanitize_state_indices(indices, 2, device)
    graph.replay()
    torch.cuda.synchronize()
    assert safe.tolist() == [1, 0]
    indices.copy_(torch.tensor([0, 0], dtype=torch.int32, device=device))
    graph.replay()
    torch.cuda.synchronize()
    assert safe.tolist() == [0, -1]
    indices.copy_(torch.tensor([-1, 2], dtype=torch.int32, device=device))
    graph.replay()
    torch.cuda.synchronize()
    assert safe.tolist() == [-1, -1]


def test_sm100_wrapper_uses_device_sanitizer_and_kernel_guard():
    source = (Path(__file__).resolve().parents[1] / "cula/ops/lightning/prefill_sm100.py").read_text()
    assert "sanitize_state_indices(initial_state_indices, state_pool.shape[0], Q.device)" in source
    assert "if state_idx < Int32(0):" in source
    assert "if state_idx >= Int32(0):" in source
