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

from __future__ import annotations

import ast
from contextlib import suppress
from pathlib import Path

import pytest
import torch
from lightning_attn_reference import chunkwise_lightning_reference, tokenwise_lightning_reference
from packaging.specifiers import SpecifierSet

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_PATH = REPO_ROOT / "cula/ops/lightning/sm90/prefill_kernel.py"
SCHEDULE_PATH = REPO_ROOT / "cula/ops/lightning/sm90/schedule.py"
WRAPPER_PATH = REPO_ROOT / "cula/ops/lightning/prefill_sm90.py"


def _parse() -> tuple[str, ast.Module]:
    source = BACKEND_PATH.read_text(encoding="utf-8")
    return source, ast.parse(source, filename=str(BACKEND_PATH))


def _parse_path(path: Path) -> tuple[str, ast.Module]:
    source = path.read_text(encoding="utf-8")
    return source, ast.parse(source, filename=str(path))


def _qualified_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _qualified_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def _class(tree: ast.Module, name: str) -> ast.ClassDef:
    return next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)


def _method(class_node: ast.ClassDef, name: str) -> ast.FunctionDef:
    return next(node for node in class_node.body if isinstance(node, ast.FunctionDef) and node.name == name)


def _function(tree: ast.Module, name: str) -> ast.FunctionDef:
    return next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)


def _calls(node: ast.AST, name: str) -> list[ast.Call]:
    return [item for item in ast.walk(node) if isinstance(item, ast.Call) and _qualified_name(item.func) == name]


def _literal_assignments(tree: ast.Module) -> dict[str, object]:
    values: dict[str, object] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            continue
        with suppress(TypeError, ValueError):
            values[node.targets[0].id] = ast.literal_eval(node.value)
    return values


def test_kernel_exposes_only_production_entrypoints() -> None:
    source, tree = _parse()
    compile(source, str(BACKEND_PATH), "exec")
    values = _literal_assignments(tree)
    backend = _class(tree, "LightningSm90PrefillKernel")

    assert [_qualified_name(base) for base in backend.bases] == ["LightningSm90PrefillSchedule"]
    specifier = values["SUPPORTED_CUTLASS_DSL_SPECIFIER"]
    assert specifier == ">=4.6.2,<4.9"
    accepted = SpecifierSet(specifier)
    assert all(version in accepted for version in ("4.6.2", "4.6.3", "4.7.0", "4.8.0", "4.8.1"))
    assert all(version not in accepted for version in ("4.6.1", "4.9.0"))
    assert values["DECAY_LUT_ENTRIES"] == 65
    assert SCHEDULE_PATH.exists()
    assert not any(isinstance(node, ast.FunctionDef) and node.name.startswith("launch_") for node in tree.body)
    assert "backend_identity" not in source
    assert "import torch" not in source


def test_real_bthd_views_head_batch_grid_and_exact_tma_rings() -> None:
    _, tree = _parse()
    backend = _class(tree, "LightningSm90PrefillKernel")
    call = _method(backend, "__call__")
    text = ast.unparse(call)

    assert "T = sequence_length" in text
    assert "specialized_T = self.sequence_length" in text
    assert "q_layout = cute.make_layout((T, D, (H, B)), stride=(D * H, 1, (D, D * H * T)))" in text
    assert "k_layout = cute.make_layout((D, T, (H, B)), stride=(1, D * H, (D, D * H * T)))" in text
    assert "vo_layout = cute.make_layout((D, T, (HV, B)), stride=(1, D * HV, (D, D * HV * T)))" in text
    assert text.count("cpasync.make_tiled_tma_atom(") == 4
    assert "grid = (1, HV, B)" in text
    assert "if cutlass.const_expr(self.is_varlen):" in text
    assert "grid = (1, HV, num_sequences)" in text
    assert "block=(self.threads_per_cta, 1, 1)" in text
    assert "min_blocks_per_mp=1" in text
    assert "assert self.dynamic_smem_bytes == DYNAMIC_SMEM_ESTIMATE_BYTES" in text
    assert "decay_lut: cute.struct.Align" in text


def test_kernel_uses_one_cta_per_head_zero_state_and_kernel_decay_lut() -> None:
    _, tree = _parse()
    backend = _class(tree, "LightningSm90PrefillKernel")
    decay_lut = _method(backend, "populate_decay_lut")
    kernel = _method(backend, "kernel_nonpersistent")
    math = _method(backend, "run_math")
    decay_lut_text = ast.unparse(decay_lut)
    kernel_text = ast.unparse(kernel)
    math_text = ast.unparse(math)

    assert "_, value_head_idx, batch_idx = cute.arch.block_idx()" in kernel_text
    assert "qk_head_idx = value_head_idx // cutlass.Int32(self.group_size)" in kernel_text
    assert kernel_text.count("cute.local_tile(") == 3
    assert kernel_text.count("[None, None, (qk_head_idx, tensor_batch_idx)]") == 2
    assert kernel_text.count("[None, None, (value_head_idx, tensor_batch_idx)]") == 1
    assert "self.populate_decay_lut(tidx, decay_s, decay_head_idx, s_decay_lut)" in kernel_text
    assert "decay_lambda = cute.exp(-decay_s[decay_head_idx], fastmath=False)" in decay_lut_text
    assert "for base in [0, 32, 64]:" in decay_lut_text
    assert "for offset in [1, 2, 4, 8, 16]:" in decay_lut_text
    assert "cute.arch.shuffle_sync_bfly" in decay_lut_text
    assert "product = product * (decay_lambda * decay_lut[cutlass.Int32(base - 1)])" in decay_lut_text
    assert "if cutlass.const_expr(base != 64):" in decay_lut_text
    assert decay_lut_text.count("cute.arch.sync_warp()") == 1
    assert decay_lut_text.index("decay_lut[index] = product") < decay_lut_text.index("cute.arch.sync_warp()")
    assert kernel_text.index("cute.arch.sync_threads()") < kernel_text.index("if warp_group_idx == 0:")
    assert "cute.arch.setmaxregister_decrease(self.register_targets[0])" in kernel_text
    assert "cute.arch.setmaxregister_increase(self.register_targets[1])" in kernel_text
    assert (
        kernel_text.index("if warp_group_idx == 0:")
        < kernel_text.index("cute.arch.setmaxregister_decrease(self.register_targets[0])")
        < kernel_text.index("if warp_idx == 0:")
    )
    assert "state_accumulator[item] = cutlass.Float32(0.0)" in math_text
    assert "if cutlass.const_expr(self.needs_initial_state):" in math_text
    assert "if cutlass.const_expr(self.needs_final_state):" in math_text
    assert "decay_lut[token + 1]" in math_text
    assert "decay_lut[valid_tokens]" in math_text
    assert "valid_tokens - cutlass.Int32(1) - token" in math_text


def test_math_preserves_current_token_recurrence_and_pipeline_lifetimes() -> None:
    _, tree = _parse()
    backend = _class(tree, "LightningSm90PrefillKernel")
    math_text = ast.unparse(_method(backend, "run_math"))
    producer_text = ast.unparse(_method(backend, "run_tma_load_producer"))

    assert "handle = load_producer.acquire_and_advance()" in producer_text
    assert "tma_bar_ptr=handle.barrier" in producer_text
    assert "handle.commit()" in producer_text
    for name in ("q", "k", "v"):
        assert f"{name}_handle = {name}_consumer.wait_and_advance()" in math_text
    assert "qk_published_barrier.sync()" in math_text
    assert "if chunk < num_chunks - cutlass.Int32(1):" in math_text
    assert "if warp_group_idx == MATH0_WARP_GROUP_INDEX:" in math_text
    assert "qk_consumed_barrier.wait_unaligned()" in math_text
    assert "qk_consumed_barrier.arrive_unaligned()" in math_text
    assert "qk_consumed_barrier.sync()" not in math_text
    assert math_text.index(
        "warpgroup.wait_group(0)", math_text.index("self.issue_wgmma_rs_accumulate(o2_rs_mma")
    ) < math_text.index("qk_consumed_barrier.wait_unaligned()")
    assert "self.issue_wgmma_rs_zero(o1_rs_mma" in math_text
    assert "self.issue_wgmma_rs_accumulate(o2_rs_mma" in math_text
    assert "self.issue_wgmma_rs_accumulate(state_rs_mma" in math_text
    assert math_text.index("q_handle.release()") < math_text.index("o2_a =")
    assert math_text.index("o_pipeline.producer_commit(o_state)") < math_text.index(
        "state_accumulator[item] = state_accumulator[item] * decay_lut[valid_tokens]"
    )
    assert math_text.index("k_handle.release()") > math_text.index("self.issue_wgmma_rs_accumulate(state_rs_mma")
    assert math_text.index("v_handle.release()") > math_text.index("self.issue_wgmma_rs_accumulate(state_rs_mma")
    assert "o_publication_fragment[item] = cutlass.BFloat16(o_copy_source[item] * scale)" in math_text
    assert "cute.copy(o_r2s_tiled_copy, o_publication_fragment, o_copy_destination)" in math_text


def test_output_store_is_head_batch_bounded_and_fully_drained() -> None:
    _, tree = _parse()
    backend = _class(tree, "LightningSm90PrefillKernel")
    epilogue_text = ast.unparse(_method(backend, "run_epilogue_store"))

    assert "output_head = o_tma_tensor[None, None, (head_idx, batch_idx)]" in epilogue_text
    assert "cute.domain_offset(" in epilogue_text
    assert "cute.zipped_divide(" in epilogue_text
    assert "cpasync.tma_partition(" in epilogue_text
    assert "cpasync.fence_tma_desc_acquire(tail_gmem_ptr)" in epilogue_text
    assert "tma_desc_ptr=tail_generic_ptr" in epilogue_text
    assert "tma_store_pipeline.producer_tail()" in epilogue_text
    assert epilogue_text.index("tma_store_pipeline.producer_tail()") < epilogue_text.index("remaining_stages = num_chunks")
    assert "PROBE_EPILOGUE" not in epilogue_text


def test_public_wrapper_compiles_exact_sm90a_kernel_without_fallback() -> None:
    source, tree = _parse_path(WRAPPER_PATH)
    compile(source, str(WRAPPER_PATH), "exec")
    compile_text = ast.unparse(_function(tree, "_compile_fixed_variant"))
    wrapper_text = ast.unparse(_function(tree, "lightning_attn_fwd"))

    assert "schedule = LightningSm90PrefillKernel(" in compile_text
    assert "cute.GPUArch(TARGET_ARCH)" in compile_text
    assert "cute.EnableTVMFFI(True)" in compile_text
    assert "make_fake_stream(use_tvm_ffi_env_stream=True)" in compile_text
    assert "compiled(" in wrapper_text
    assert "cutlass.Int32(T)" in wrapper_text
    assert "torch.cuda.synchronize" not in wrapper_text
    assert "try:" not in wrapper_text and "except" not in wrapper_text
    assert "triton" not in source.lower()
    assert SCHEDULE_PATH.exists()


def test_state_layout_gva_mapping_and_compile_time_state_paths() -> None:
    _, tree = _parse()
    backend = _class(tree, "LightningSm90PrefillKernel")
    call_text = ast.unparse(_method(backend, "__call__"))
    kernel_text = ast.unparse(_method(backend, "kernel_nonpersistent"))
    math_text = ast.unparse(_method(backend, "run_math"))
    load_text = ast.unparse(_method(backend, "load_state_fragment"))
    store_text = ast.unparse(_method(backend, "store_state_fragment"))

    assert "HV = self.value_heads" in call_text
    assert "initial_state_in.shape[0]" in call_text
    assert "expected_state_elements = state_batches * HV * VALUE_DIM * HEAD_DIM" in call_text
    assert (
        "state_layout = cute.make_layout((HEAD_DIM, VALUE_DIM, (HV, state_batches)), "
        "stride=(1, HEAD_DIM, (HEAD_DIM * VALUE_DIM, HV * HEAD_DIM * VALUE_DIM)))"
    ) in call_text
    assert "grid = (1, HV, B)" in call_text
    assert "qk_head_idx = value_head_idx // cutlass.Int32(self.group_size)" in kernel_text
    assert "if cutlass.const_expr(self.decay_heads == self.qk_heads):" in kernel_text
    assert "initial_state_head = initial_state[None, None, (value_head_idx, state_idx)]" in math_text
    assert "final_state_head = final_state[None, None, (value_head_idx, state_idx)]" in math_text
    assert "_swap_first_two_modes(global_state)" in load_text
    assert "_swap_first_two_modes(global_state)" in store_text
    assert "partition_S" in load_text and "partition_D" in store_text


def test_scale_changes_only_output_publication() -> None:
    _, tree = _parse()
    backend = _class(tree, "LightningSm90PrefillKernel")
    math_text = ast.unparse(_method(backend, "run_math"))

    scale_sites = [
        node
        for node in ast.walk(_method(backend, "run_math"))
        if isinstance(node, ast.Name) and node.id == "scale" and isinstance(node.ctx, ast.Load)
    ]
    assert len(scale_sites) == 1
    assert "cutlass.BFloat16(o_copy_source[item] * scale)" in math_text
    state_tail = math_text[math_text.index("state_accumulator[item] = state_accumulator[item] * decay_lut") :]
    assert "* scale" not in state_tail


def test_fixed_public_wrapper_freezes_state_and_gva_contract() -> None:
    kernel_source, _ = _parse()
    wrapper_source, wrapper_tree = _parse_path(WRAPPER_PATH)
    wrapper = _function(wrapper_tree, "lightning_attn_fwd")
    wrapper_text = ast.unparse(wrapper)
    validation_text = ast.unparse(_function(wrapper_tree, "_validate_fixed_inputs"))

    assert "HV < H or HV % H" in validation_text
    assert "decay_s.shape not in {(H,), (HV,)}" in validation_text
    assert "initial_state.shape != (B, HV, VALUE_DIM, HEAD_DIM)" in validation_text
    assert "math.isfinite(float(scale))" in validation_text
    assert "initial_state is not None" in wrapper_text
    assert "output_final_state" in wrapper_text
    assert "torch.empty((B, HV, VALUE_DIM, HEAD_DIM)" in wrapper_text
    assert (
        "initial_arg = initial_state.view(B, HV, VALUE_DIM, HEAD_DIM) if initial_state is not None else decay" in wrapper_text
    )
    assert "torch.cuda.synchronize" not in wrapper_text
    assert not _calls(wrapper, "torch.Tensor.item")
    assert not _calls(wrapper, "torch.isfinite")
    assert "try:" not in wrapper_text and "except" not in wrapper_text
    assert "triton" not in (kernel_source + wrapper_source).lower()


def test_packed_mapping_tail_store_and_state_pool_contract() -> None:
    source, tree = _parse()
    wrapper_source, wrapper_tree = _parse_path(WRAPPER_PATH)
    backend = _class(tree, "LightningSm90PrefillKernel")
    call_text = ast.unparse(_method(backend, "__call__"))
    kernel_text = ast.unparse(_method(backend, "kernel_nonpersistent"))
    epilogue_text = ast.unparse(_method(backend, "run_epilogue_store"))
    validation = _function(wrapper_tree, "_validate_varlen_inputs")
    validation_text = ast.unparse(validation)
    wrapper = _function(wrapper_tree, "lightning_attn_fwd_varlen")
    wrapper_text = ast.unparse(wrapper)
    persistent_text = ast.unparse(_method(backend, "kernel_varlen_persistent"))
    persistent_scheduler_text = ast.unparse(_method(backend, "run_persistent_scheduler"))
    persistent_work_text = ast.unparse(_method(backend, "run_persistent_work_unit"))
    tail_gmem_text = ast.unparse(_method(backend, "tail_tensormap_gmem_ptr"))
    tail_generic_text = ast.unparse(_method(backend, "tail_tensormap_generic_ptr"))

    wrapper_values = _literal_assignments(wrapper_tree)
    assert wrapper_values["VARLEN_NONPERSISTENT_BACKEND_IDENTITY"] == (
        "cula.lightning.sm90a.cutedsl.prefill.varlen.nonpersistent"
    )
    assert wrapper_values["VARLEN_PERSISTENT_BACKEND_IDENTITY"] == (
        "cula.lightning.sm90a.cutedsl.prefill.varlen.persistent_static"
    )
    assert "cute.size(cu_seqlens_in) != self.num_sequences + 1" in call_text
    assert "grid = (1, HV, num_sequences)" in call_text
    assert "sequence_bos = cu_seqlens[batch_idx]" in kernel_text
    assert "tensormap_workspace_slot = cutlass.Int32(0)" in kernel_text
    assert "if cutlass.const_expr(self.is_varlen):" in kernel_text
    assert "tensormap_workspace_slot = batch_idx * cutlass.Int32(self.value_heads) + value_head_idx" in kernel_text
    assert "sequence_length_use = cu_seqlens[batch_idx + cutlass.Int32(1)] - sequence_bos" in kernel_text
    assert "state_idx = initial_state_indices[batch_idx]" in kernel_text
    assert "if state_idx >= cutlass.Int32(0):" in kernel_text
    assert "sequence_idx = work_idx // cutlass.Int32(self.value_heads)" in persistent_scheduler_text
    assert "if initial_state_indices[sequence_idx] >= cutlass.Int32(0):" in persistent_scheduler_text
    assert "sanitize_state_indices(initial_state_indices, pool_size, Q.device)" in wrapper_text
    assert "cute.domain_offset((sequence_bos, cutlass.Int32(0)), q_head)" in kernel_text
    assert "cute.domain_offset((cutlass.Int32(0), sequence_bos), k_head)" in kernel_text
    assert "needs_tail_tensormap = sequence_idx < num_sequences - cutlass.Int32(1)" in epilogue_text
    assert "self.create_tail_tensormap(" in epilogue_text
    assert "use_tail_tensormap = needs_tail_tensormap and valid_tokens != cutlass.Int32(64)" in epilogue_text
    assert "local_epilogue_tid" not in epilogue_text
    assert "if token < valid_tokens:" not in epilogue_text
    assert "cu_seqlens.dtype != torch.int32" in validation_text
    assert "initial_state_indices.dtype not in (" in validation_text
    assert "state_pool.shape[1:] != (HV, VALUE_DIM, HEAD_DIM)" in validation_text
    assert "torch.arange(N, dtype=torch.int32, device=Q.device)" in wrapper_text
    assert "state_pool_view, state_pool_view" in wrapper_text
    assert "get_device_sm_count(Q.device)" in wrapper_text
    assert "work_units = N * HV" in wrapper_text
    assert "persistent_ctas = min(work_units, sm_count)" in wrapper_text
    assert "workspace_slots = persistent_ctas" in wrapper_text
    assert "workspace_slots = work_units" in wrapper_text
    assert "_get_cache_buf('lightning_sm90_prefill_tensormaps', tensormaps_bytes, Q.device)[:tensormaps_bytes]" in wrapper_text
    assert "kernel = self.kernel_varlen_persistent(*kernel_args)" in call_text
    assert "grid = (launch_ctas, 1, 1)" in call_text
    assert "self.run_persistent_scheduler" in persistent_text
    assert "work_idx = cutlass.Int32(cta_idx)" in persistent_scheduler_text
    assert "work_idx = work_idx + work_stride" in persistent_scheduler_text
    assert "while work_idx < total_work_units:" in persistent_scheduler_text
    assert "self.run_persistent_work_unit(tidx, warp_idx, warp_group_idx, work_idx, cta_idx" in (persistent_scheduler_text)
    assert "cute.arch.fence_view_async_shared()" in persistent_scheduler_text
    assert "cute.arch.sync_threads()" in persistent_scheduler_text
    assert "self.run_persistent_work_unit" in persistent_scheduler_text
    assert "PipelineTmaAsync" not in persistent_text
    assert "o_producer_state" in persistent_work_text
    assert "o_wait_state" in persistent_work_text and "o_release_state" in persistent_work_text
    assert "self.run_tma_load_producer" in persistent_work_text
    assert "self.run_math" in persistent_work_text
    assert "self.run_epilogue_store" in persistent_work_text
    assert "tensormap_workspace_slot, g_tensormaps" in persistent_work_text
    assert "workspace_slot * cutlass.Int32(TENSORMAP_BYTES)" in tail_gmem_text
    assert "workspace_slot * cutlass.Int32(TENSORMAP_BYTES)" in tail_generic_text
    assert "%smid" not in source
    assert "_smid" not in source
    assert persistent_work_text.count("q_pipeline = pipeline.PipelineTmaAsync.create") == 1
    assert "torch.cuda.synchronize" not in wrapper_text
    assert not _calls(validation, "torch.Tensor.item")
    assert not _calls(wrapper, "torch.Tensor.item")
    assert "triton" not in (source + wrapper_source).lower()


@pytest.mark.parametrize(("num_sequences", "value_heads"), [(2, 1), (10, 64), (20, 64)])
def test_packed_tensormap_workspace_slots_are_unique_and_bounded(
    num_sequences: int,
    value_heads: int,
) -> None:
    work_units = num_sequences * value_heads
    nonpersistent_slots = [
        sequence_idx * value_heads + value_head_idx
        for sequence_idx in range(num_sequences)
        for value_head_idx in range(value_heads)
    ]

    assert nonpersistent_slots == list(range(work_units))
    assert max(nonpersistent_slots) < work_units

    persistent_ctas = min(work_units, 78)
    persistent_slots = list(range(persistent_ctas))
    assert len(set(persistent_slots)) == persistent_ctas
    assert max(persistent_slots) < persistent_ctas


def test_reference_gva_continuation_scale_and_basis_orientation() -> None:
    generator = torch.Generator().manual_seed(44017)
    batch, length, qk_heads, value_heads, key_dim, value_dim = 2, 67, 2, 4, 5, 3
    q = (torch.randn(batch, length, qk_heads, key_dim, generator=generator) * 0.03).to(torch.bfloat16)
    k = (torch.randn(batch, length, qk_heads, key_dim, generator=generator) * 0.01).to(torch.bfloat16)
    v = (torch.randn(batch, length, value_heads, value_dim, generator=generator) * 0.1).to(torch.bfloat16)
    h0 = torch.randn(batch, value_heads, value_dim, key_dim, generator=generator) * 0.07
    h0_before = h0.clone()
    decay_hv = torch.tensor((0.0, 0.009, 0.021, 0.037), dtype=torch.float32)

    full_output, full_state = tokenwise_lightning_reference(
        q,
        k,
        v,
        decay_hv,
        scale=0.73,
        initial_state=h0,
        output_final_state=True,
    )
    assert torch.equal(h0, h0_before)
    assert full_state is not None

    split = 33
    prefix_output, prefix_state = tokenwise_lightning_reference(
        q[:, :split],
        k[:, :split],
        v[:, :split],
        decay_hv,
        scale=0.73,
        initial_state=h0,
        output_final_state=True,
    )
    assert prefix_state is not None
    suffix_output, suffix_state = tokenwise_lightning_reference(
        q[:, split:],
        k[:, split:],
        v[:, split:],
        decay_hv,
        scale=0.73,
        initial_state=prefix_state,
        output_final_state=True,
    )
    assert suffix_state is not None
    assert torch.equal(torch.cat((prefix_output, suffix_output), dim=1), full_output)
    assert torch.equal(suffix_state, full_state)

    _, state_other_scale = tokenwise_lightning_reference(
        q,
        k,
        v,
        decay_hv,
        scale=-1.25,
        initial_state=h0,
        output_final_state=True,
    )
    assert torch.equal(state_other_scale, full_state)

    chunk_output, chunk_state = chunkwise_lightning_reference(
        q,
        k,
        v,
        decay_hv,
        scale=0.73,
        chunk_size=64,
        initial_state=h0,
        output_final_state=True,
    )
    torch.testing.assert_close(chunk_output, full_output, atol=2.0e-6, rtol=2.0e-5)
    torch.testing.assert_close(chunk_state, full_state, atol=2.0e-6, rtol=2.0e-5)

    basis_q = torch.zeros(1, 1, 1, key_dim, dtype=torch.bfloat16)
    basis_k = torch.zeros_like(basis_q)
    basis_v = torch.zeros(1, 1, 2, value_dim, dtype=torch.bfloat16)
    basis_q[0, 0, 0, 1] = 1
    basis_state = torch.zeros(1, 2, value_dim, key_dim, dtype=torch.float32)
    basis_state[0, 1, 2, 1] = 3
    basis_output, _ = tokenwise_lightning_reference(
        basis_q,
        basis_k,
        basis_v,
        torch.zeros(2),
        initial_state=basis_state,
        output_final_state=False,
    )
    assert basis_output[0, 0, 1, 2] == 3
    assert basis_output.count_nonzero() == 1


@pytest.mark.parametrize("sequence_length", (1, 31, 32, 63, 64, 65, 127, 128, 129, 257))
def test_zero_state_semantics_cover_all_length_boundaries(sequence_length: int) -> None:
    generator = torch.Generator().manual_seed(23000 + sequence_length)
    q = (torch.randn(2, sequence_length, 3, 4, generator=generator) * 0.03).to(torch.bfloat16)
    k = (torch.randn(2, sequence_length, 3, 4, generator=generator) * 0.01).to(torch.bfloat16)
    v = (torch.randn(2, sequence_length, 3, 5, generator=generator) * 0.1).to(torch.bfloat16)
    decay_s = torch.tensor((0.005, 0.017, 0.031), dtype=torch.float32)

    tokenwise, tokenwise_state = tokenwise_lightning_reference(
        q,
        k,
        v,
        decay_s,
        scale=1.0,
        initial_state=None,
        output_final_state=False,
    )
    chunkwise, chunkwise_state = chunkwise_lightning_reference(
        q,
        k,
        v,
        decay_s,
        scale=1.0,
        chunk_size=64,
        initial_state=None,
        output_final_state=False,
    )
    assert tokenwise_state is None
    assert chunkwise_state is None
    torch.testing.assert_close(chunkwise, tokenwise, atol=2.0e-6, rtol=2.0e-5)


@pytest.mark.cula_fast
@pytest.mark.sm90_only
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_sm90_prefill_reuses_compiled_kernel_across_fixed_and_varlen_shapes() -> None:
    from cula.ops.lightning import prefill_sm90 as p90
    from cula.utils import get_device_sm_count

    torch.manual_seed(7)
    H, HV, D = 4, 8, 128
    decay = torch.linspace(0.02, 0.2, HV, device="cuda", dtype=torch.float32)

    def _assert_close_nontrivial(actual: torch.Tensor, ref: torch.Tensor, *, atol: float, rtol: float, rel_tol: float) -> None:
        ref_f = ref.float()
        act_f = actual.float()
        assert ref_f.abs().max().item() > 10.0 * atol, (
            f"reference signal too small ({ref_f.abs().max().item():.3e}) for atol={atol}"
        )
        torch.testing.assert_close(act_f, ref_f, atol=atol, rtol=rtol)
        rel_l2 = (act_f - ref_f).norm().item() / ref_f.norm().item()
        assert rel_l2 < rel_tol, f"relative L2 error {rel_l2:.4e} >= {rel_tol}"

    # Fixed-length reuse across multiple (B, T) shapes including singleton-stride views.
    p90._compiled_fixed_variants.clear()
    for i, (B, T) in enumerate(((1, 1), (1, 64), (2, 129), (4, 256))):
        q = (torch.randn(B, T, H, D, device="cuda") * 0.2).to(torch.bfloat16)
        k = (torch.randn(B, T, H, D, device="cuda") * 0.2).to(torch.bfloat16)
        v = (torch.randn(B, T, HV, D, device="cuda") * 0.2).to(torch.bfloat16)
        s0 = torch.randn(B, HV, D, D, device="cuda", dtype=torch.float32) * 0.2
        if i == 0:
            q = torch.cat([q, q], dim=0)[::2]
            k = torch.cat([k, k], dim=0)[::2]
            v = torch.cat([v, v], dim=0)[::2]
            s0 = torch.cat([s0, s0], dim=0)[::2]
        out, sf = p90.lightning_attn_fwd(q, k, v, decay, scale=D**-0.5, initial_state=s0, output_final_state=True)
        ref_o, ref_s = chunkwise_lightning_reference(
            q.cpu(), k.cpu(), v.cpu(), decay.cpu(), scale=D**-0.5, initial_state=s0.cpu()
        )
        _assert_close_nontrivial(out.cpu(), ref_o, atol=5e-3, rtol=2e-2, rel_tol=1e-2)
        _assert_close_nontrivial(sf.cpu(), ref_s, atol=5e-3, rtol=2e-2, rel_tol=1e-2)
    assert len(p90._compiled_fixed_variants) == 1

    # Packed varlen reuse across varying total_T, num_sequences, pool_size, and persistent CTAs,
    # including a pack with more (sequence, HV) work units than device SMs to exercise work_stride.
    sm_count = get_device_sm_count(decay.device)
    multi_wave_n = max(4, sm_count // HV + 3)
    multi_wave_lens = [17 + (j * 13) % 79 for j in range(multi_wave_n)]
    assert multi_wave_n * HV > sm_count

    for persistent in (True, False):
        p90._compiled_varlen_variants.clear()
        packs = (
            ([1, 65], 4),
            ([128, 73, 19, 256], 8),
            (multi_wave_lens, multi_wave_n + 4),
            ([33], 2),
        )
        for seq_lens, pool_size in packs:
            total_t = sum(seq_lens)
            n_seqs = len(seq_lens)
            cu = torch.tensor([0] + [sum(seq_lens[: j + 1]) for j in range(n_seqs)], dtype=torch.int32, device="cuda")
            q = (torch.randn(1, total_t, H, D, device="cuda") * 0.2).to(torch.bfloat16)
            k = (torch.randn(1, total_t, H, D, device="cuda") * 0.2).to(torch.bfloat16)
            v = (torch.randn(1, total_t, HV, D, device="cuda") * 0.2).to(torch.bfloat16)
            pool = torch.randn(pool_size, HV, D, D, device="cuda", dtype=torch.float32) * 0.2
            pool_orig = pool.clone()
            idx = torch.arange(pool_size - n_seqs, pool_size, dtype=torch.int32, device="cuda")
            out, out_pool = p90.lightning_attn_fwd_varlen(
                q, k, v, decay, cu, scale=D**-0.5, state_pool=pool, initial_state_indices=idx, persistent=persistent
            )
            for s_i in range(n_seqs):
                bos, eos = int(cu[s_i].item()), int(cu[s_i + 1].item())
                slot = int(idx[s_i].item())
                ref_o, ref_s = chunkwise_lightning_reference(
                    q[:, bos:eos].cpu(),
                    k[:, bos:eos].cpu(),
                    v[:, bos:eos].cpu(),
                    decay.cpu(),
                    scale=D**-0.5,
                    initial_state=pool_orig[slot : slot + 1].cpu(),
                )
                _assert_close_nontrivial(out[:, bos:eos].cpu(), ref_o, atol=5e-3, rtol=2e-2, rel_tol=1e-2)
                _assert_close_nontrivial(out_pool[slot : slot + 1].cpu(), ref_s, atol=5e-3, rtol=2e-2, rel_tol=1e-2)
        assert len(p90._compiled_varlen_variants) == 1


@pytest.mark.cula_fast
@pytest.mark.sm90_only
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_sm90_prefill_rejects_empty_batch() -> None:
    from cula.ops.lightning import prefill_sm90 as p90

    H, HV, D = 4, 8, 128
    q = torch.empty((0, 64, H, D), dtype=torch.bfloat16, device="cuda")
    k = torch.empty((0, 64, H, D), dtype=torch.bfloat16, device="cuda")
    v = torch.empty((0, 64, HV, D), dtype=torch.bfloat16, device="cuda")
    decay = torch.linspace(0.02, 0.2, HV, dtype=torch.float32, device="cuda")
    with pytest.raises(ValueError, match="positive batch size"):
        p90.lightning_attn_fwd(q, k, v, decay)


@pytest.mark.cula_fast
@pytest.mark.sm90_only
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_sm90_varlen_cuda_graph_capture_survives_eager_workspace_growth() -> None:
    from cula.ops.lightning import prefill_sm90 as p90
    from cula.utils import _cache_buf

    torch.manual_seed(17)
    H, HV, D = 2, 4, 128
    scale = D**-0.5
    decay = torch.linspace(0.02, 0.2, HV, device="cuda", dtype=torch.float32)

    # Small nonpersistent pack [1, 65] (2 * 4 = 8 TensorMap slots)
    small_lens = [1, 65]
    small_t = sum(small_lens)
    cu_small = torch.tensor([0, 1, 66], dtype=torch.int32, device="cuda")
    idx_small = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    q_s = (torch.randn(1, small_t, H, D, device="cuda") * 0.2).to(torch.bfloat16)
    k_s = (torch.randn(1, small_t, H, D, device="cuda") * 0.2).to(torch.bfloat16)
    v_s = (torch.randn(1, small_t, HV, D, device="cuda") * 0.2).to(torch.bfloat16)
    pool_s_init = torch.randn(2, HV, D, D, device="cuda", dtype=torch.float32) * 0.2
    pool_s = pool_s_init.clone()

    # Reference outputs/state on disjoint buffers
    ref_o, ref_s = p90.lightning_attn_fwd_varlen(
        q_s,
        k_s,
        v_s,
        decay,
        cu_small,
        scale=scale,
        state_pool=pool_s_init.clone(),
        initial_state_indices=idx_small,
        persistent=False,
    )

    stream = torch.cuda.Stream()
    _cache_buf.clear()
    with torch.cuda.stream(stream):
        # Warmup on the capture stream
        p90.lightning_attn_fwd_varlen(
            q_s,
            k_s,
            v_s,
            decay,
            cu_small,
            scale=scale,
            state_pool=pool_s_init.clone(),
            initial_state_indices=idx_small,
            persistent=False,
        )
        stream.synchronize()

        pool_s.copy_(pool_s_init)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out_g, _ = p90.lightning_attn_fwd_varlen(
                q_s,
                k_s,
                v_s,
                decay,
                cu_small,
                scale=scale,
                state_pool=pool_s,
                initial_state_indices=idx_small,
                persistent=False,
            )

        # Force eager _get_cache_buf growth on the same stream with a much larger pack (16 * 4 = 64 slots)
        big_lens = [17] * 16
        big_t = sum(big_lens)
        cu_big = torch.arange(0, big_t + 1, 17, dtype=torch.int32, device="cuda")
        q_b = (torch.randn(1, big_t, H, D, device="cuda") * 0.2).to(torch.bfloat16)
        k_b = (torch.randn(1, big_t, H, D, device="cuda") * 0.2).to(torch.bfloat16)
        v_b = (torch.randn(1, big_t, HV, D, device="cuda") * 0.2).to(torch.bfloat16)
        p90.lightning_attn_fwd_varlen(q_b, k_b, v_b, decay, cu_big, scale=scale, persistent=False)

        # Allocate sentinel tensors that could reclaim freed eager TensorMap storage
        sentinels = [torch.full((1024,), 0x5A, dtype=torch.uint8, device="cuda") for _ in range(8)]

        # Replay captured graph and verify sentinel integrity + exact numerical parity
        pool_s.copy_(pool_s_init)
        out_g.zero_()
        graph.replay()
        stream.synchronize()

    for s_buf in sentinels:
        assert (s_buf == 0x5A).all(), "CUDA graph replay corrupted sentinel allocation!"
    torch.testing.assert_close(out_g.float(), ref_o.float(), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(pool_s, ref_s, atol=1e-4, rtol=1e-4)


@pytest.mark.cula_fast
@pytest.mark.sm90_only
def test_sm90_varlen_cuda_graph_capture_cross_device_survives_eager_workspace_growth() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    sm90_indices = [i for i in range(torch.cuda.device_count()) if torch.cuda.get_device_capability(i)[0] == 9]
    if len(sm90_indices) < 2:
        pytest.skip("At least two SM90 GPUs are required")

    from cula import utils as cula_utils
    from cula.ops.lightning import prefill_sm90 as p90

    dev_a = torch.device(f"cuda:{sm90_indices[0]}")
    dev_b = torch.device(f"cuda:{sm90_indices[1]}")

    torch.manual_seed(23)
    H, HV, D = 2, 4, 128
    scale = D**-0.5

    with torch.cuda.device(dev_b):
        decay = torch.linspace(0.02, 0.2, HV, device=dev_b, dtype=torch.float32)
        small_lens = [1, 65]
        small_t = sum(small_lens)
        cu_small = torch.tensor([0, 1, 66], dtype=torch.int32, device=dev_b)
        idx_small = torch.tensor([0, 1], dtype=torch.int32, device=dev_b)
        q_s = (torch.randn(1, small_t, H, D, device=dev_b) * 0.2).to(torch.bfloat16)
        k_s = (torch.randn(1, small_t, H, D, device=dev_b) * 0.2).to(torch.bfloat16)
        v_s = (torch.randn(1, small_t, HV, D, device=dev_b) * 0.2).to(torch.bfloat16)
        pool_s_init = torch.randn(2, HV, D, D, device=dev_b, dtype=torch.float32) * 0.2
        pool_s = pool_s_init.clone()

        # Reference on disjoint buffers on device B
        ref_o, ref_s = p90.lightning_attn_fwd_varlen(
            q_s,
            k_s,
            v_s,
            decay,
            cu_small,
            scale=scale,
            state_pool=pool_s_init.clone(),
            initial_state_indices=idx_small,
            persistent=False,
        )
        assert ref_o.device == dev_b and ref_o.abs().max().item() > 0

        stream_b = torch.cuda.Stream(device=dev_b)
        cula_utils._cache_buf.clear()
        with torch.cuda.stream(stream_b):
            # Warm small nonpersistent pack on device B to populate B's eager cache
            p90.lightning_attn_fwd_varlen(
                q_s,
                k_s,
                v_s,
                decay,
                cu_small,
                scale=scale,
                state_pool=pool_s_init.clone(),
                initial_state_indices=idx_small,
                persistent=False,
            )
            stream_b.synchronize()

            stream_b_ptr = int(stream_b.cuda_stream)
            b_keys_before = {k: v for k, v in cula_utils._cache_buf.items() if k[1] == dev_b and k[2] == stream_b_ptr}
            assert b_keys_before, "expected warmed eager cache entries on device B"
            eager_ptrs_before = {k: v.data_ptr() for k, v in b_keys_before.items()}

            captured_bufs: list[torch.Tensor] = []
            orig_get_cache_buf = cula_utils._get_cache_buf

            def _spy_get_cache_buf(name: str, nbytes: int, device: torch.device) -> torch.Tensor:
                buf = orig_get_cache_buf(name, nbytes, device)
                captured_bufs.append(buf)
                return buf

            pool_s.copy_(pool_s_init)
            graph = torch.cuda.CUDAGraph()
            orig_p90_get_cache_buf = p90._get_cache_buf
            p90._get_cache_buf = _spy_get_cache_buf
            try:
                # Switch current device to A around the call with B's tensors
                with torch.cuda.graph(graph, stream=stream_b), torch.cuda.device(dev_a):
                    out_g, _ = p90.lightning_attn_fwd_varlen(
                        q_s,
                        k_s,
                        v_s,
                        decay,
                        cu_small,
                        scale=scale,
                        state_pool=pool_s,
                        initial_state_indices=idx_small,
                        persistent=False,
                    )
            finally:
                p90._get_cache_buf = orig_p90_get_cache_buf

            assert out_g.device == dev_b
            assert captured_bufs, "expected TensorMap scratch allocation during capture"
            for buf in captured_bufs:
                assert buf.device == dev_b
                assert buf.data_ptr() not in eager_ptrs_before.values(), (
                    "captured scratch must be independent of device B eager cache"
                )
            for k, ptr in eager_ptrs_before.items():
                assert cula_utils._cache_buf[k].data_ptr() == ptr

            # Grow device B's eager cache on stream_b with a larger pack (16 * 4 = 64 slots)
            big_lens = [17] * 16
            big_t = sum(big_lens)
            cu_big = torch.arange(0, big_t + 1, 17, dtype=torch.int32, device=dev_b)
            q_b = (torch.randn(1, big_t, H, D, device=dev_b) * 0.2).to(torch.bfloat16)
            k_b = (torch.randn(1, big_t, H, D, device=dev_b) * 0.2).to(torch.bfloat16)
            v_b = (torch.randn(1, big_t, HV, D, device=dev_b) * 0.2).to(torch.bfloat16)
            p90.lightning_attn_fwd_varlen(q_b, k_b, v_b, decay, cu_big, scale=scale, persistent=False)

            # Allocate sentinel tensors on device B that could reclaim freed eager cache memory
            sentinels = [torch.full((1024,), 0x5A, dtype=torch.uint8, device=dev_b) for _ in range(8)]

            # Replay captured graph on device B and verify sentinel + numerical parity
            pool_s.copy_(pool_s_init)
            out_g.zero_()
            graph.replay()
            stream_b.synchronize()

    for s_buf in sentinels:
        assert (s_buf == 0x5A).all(), "cross-device CUDA graph replay corrupted sentinel allocation!"
    torch.testing.assert_close(out_g.float(), ref_o.float(), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(pool_s, ref_s, atol=1e-4, rtol=1e-4)


def _sm90_varlen_case(seq_len: int, n_seq: int, pool_size: int, indices_list, seed: int = 0):
    import cula.lightning as public

    generator = torch.Generator(device="cuda").manual_seed(seed)
    T = seq_len * n_seq
    q = torch.randn(1, T, 2, 128, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.05
    k = torch.randn(1, T, 2, 128, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.05
    v = torch.randn(1, T, 4, 128, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.05
    decay = torch.full((4,), 0.1, device="cuda", dtype=torch.float32)
    cu = torch.arange(0, T + 1, seq_len, device="cuda", dtype=torch.int32)
    pool = torch.randn(pool_size, 4, 128, 128, device="cuda", dtype=torch.float32) * 0.01
    indices = torch.tensor(indices_list, device="cuda", dtype=torch.int32)
    return public, q, k, v, decay, cu, pool, indices


@pytest.mark.parametrize("persistent", [True, False])
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="SM90 CUDA device required",
)
def test_sm90_packed_state_indices_skip_negative_oob_and_duplicate(persistent: bool):
    public, q, k, v, decay, cu, pool, indices = _sm90_varlen_case(64, 4, 3, [0, 0, -1, 3], seed=17)
    initial_pool = pool.clone()
    out, updated = public.lightning_attn_fwd_varlen(
        q, k, v, decay, cu, state_pool=pool, initial_state_indices=indices, persistent=persistent
    )
    ref_out, ref_state = tokenwise_lightning_reference(
        q[:, :64], k[:, :64], v[:, :64], decay, scale=1.0, initial_state=initial_pool[:1], output_final_state=True
    )
    assert out.shape == (1, 256, 4, 128)
    torch.testing.assert_close(out[:, :64].float(), ref_out.float(), atol=2e-2, rtol=2e-2)
    assert torch.all(out[:, 64:] == 0)
    torch.testing.assert_close(updated[0], ref_state[0], atol=2e-2, rtol=2e-2)
    assert torch.equal(updated[1], initial_pool[1])
    assert torch.equal(updated[2], initial_pool[2])


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="SM90 CUDA device required",
)
def test_sm90_persistent_skipped_work_resumes_valid_work_single_cta():
    from cula.ops.lightning import prefill_sm90 as p90

    public, q, k, v, decay, cu, pool, indices = _sm90_varlen_case(64, 3, 2, [0, 0, 1], seed=20)
    initial_pool = pool.clone()
    orig = p90.get_device_sm_count
    p90.get_device_sm_count = lambda _device: 1
    try:
        out, updated = public.lightning_attn_fwd_varlen(
            q, k, v, decay, cu, state_pool=pool, initial_state_indices=indices, persistent=True
        )
    finally:
        p90.get_device_sm_count = orig
    assert out.shape == (1, 192, 4, 128)
    assert torch.all(out[:, 64:128] == 0)
    ref0, ref_s0 = tokenwise_lightning_reference(
        q[:, :64], k[:, :64], v[:, :64], decay, scale=1.0, initial_state=initial_pool[:1], output_final_state=True
    )
    ref2, ref_s2 = tokenwise_lightning_reference(
        q[:, 128:192],
        k[:, 128:192],
        v[:, 128:192],
        decay,
        scale=1.0,
        initial_state=initial_pool[1:2],
        output_final_state=True,
    )
    torch.testing.assert_close(out[:, :64].float(), ref0.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out[:, 128:192].float(), ref2.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(updated[0], ref_s0[0], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(updated[1], ref_s2[0], atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="SM90 CUDA device required",
)
def test_sm90_explicit_state_slots_capture_replay_matches_eager():
    public, q, k, v, decay, cu, initial_pool, indices = _sm90_varlen_case(64, 2, 2, [1, 0], seed=18)
    eager_pool = initial_pool.clone()
    eager_out, _ = public.lightning_attn_fwd_varlen(q, k, v, decay, cu, state_pool=eager_pool, initial_state_indices=indices)
    warm_pool = initial_pool.clone()
    warm_indices = indices.clone()
    public.lightning_attn_fwd_varlen(q, k, v, decay, cu, state_pool=warm_pool, initial_state_indices=warm_indices)
    torch.cuda.synchronize()
    pool_cap = initial_pool.clone()
    indices_cap = indices.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_cap, pool_cap = public.lightning_attn_fwd_varlen(
            q, k, v, decay, cu, state_pool=pool_cap, initial_state_indices=indices_cap
        )
    pool_cap.copy_(initial_pool)
    out_cap.zero_()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out_cap.float(), eager_out.float(), atol=0.0, rtol=0.0)
    torch.testing.assert_close(pool_cap, eager_pool, atol=0.0, rtol=0.0)
    # Replay with a duplicate slot must not race on the shared slot.
    indices_cap.copy_(torch.tensor([0, 0], dtype=torch.int32, device="cuda"))
    pool_cap.copy_(initial_pool)
    graph.replay()
    torch.cuda.synchronize()
    ref_pool = initial_pool.clone()
    ref_out, _ = public.lightning_attn_fwd_varlen(q, k, v, decay, cu, state_pool=ref_pool, initial_state_indices=indices_cap)
    assert torch.equal(pool_cap[1], initial_pool[1])
    assert torch.all(out_cap[:, 64:] == 0)
    torch.testing.assert_close(out_cap.float(), ref_out.float(), atol=0.0, rtol=0.0)
    torch.testing.assert_close(pool_cap, ref_pool, atol=0.0, rtol=0.0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="SM90 CUDA device required",
)
def test_sm90_accepts_int64_state_indices():
    public, q, k, v, decay, cu, pool, indices = _sm90_varlen_case(64, 2, 2, [1, 0], seed=19)
    out32, pool32 = public.lightning_attn_fwd_varlen(
        q, k, v, decay, cu, state_pool=pool.clone(), initial_state_indices=indices.to(torch.int32), persistent=False
    )
    out64, pool64 = public.lightning_attn_fwd_varlen(
        q, k, v, decay, cu, state_pool=pool.clone(), initial_state_indices=indices.to(torch.int64), persistent=False
    )
    torch.testing.assert_close(out64.float(), out32.float(), atol=0.0, rtol=0.0)
    torch.testing.assert_close(pool64, pool32, atol=0.0, rtol=0.0)
