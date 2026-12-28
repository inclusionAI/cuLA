# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _parse(rel_path: str) -> ast.Module:
    path = REPO_ROOT / rel_path
    return ast.parse(path.read_text(), filename=str(path))


def _call_name(node: ast.AST) -> str | None:
    if not isinstance(node, ast.Call):
        return None
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def _is_elect_one_context(with_item: ast.withitem) -> bool:
    return _call_name(with_item.context_expr) == "elect_one"


def _find_function(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"Function {name!r} not found")


def test_dealloc_tmem_is_not_inside_elect_one():
    """tcgen05.dealloc.sync.aligned is warp-collective and must not run under elect_one."""
    failures = []
    for path in (REPO_ROOT / "cula").rglob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path))
        parents = {}
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                parents[child] = parent

        for node in ast.walk(tree):
            if _call_name(node) != "dealloc_tmem":
                continue
            ancestor = parents.get(node)
            while ancestor is not None:
                if isinstance(ancestor, ast.With | ast.AsyncWith) and any(
                    _is_elect_one_context(item) for item in ancestor.items
                ):
                    failures.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")
                    break
                ancestor = parents.get(ancestor)

    assert not failures, "dealloc_tmem must be warp-collective (outside elect_one): " + ", ".join(failures)


def test_sm100_bwd_wy_tmem_load_fences_follow_wait():
    """tcgen05_fence_before must follow fence_view_async_tmem_load, not precede it."""
    tree = _parse("cula/ops/kda/sm100/bwd_wy_dqkg.py")
    inverted = []
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if not isinstance(body, list):
            continue
        for first, second in zip(body, body[1:]):
            if (
                isinstance(first, ast.Expr)
                and isinstance(second, ast.Expr)
                and _call_name(first.value) == "tcgen05_fence_before"
                and _call_name(second.value) == "fence_view_async_tmem_load"
            ):
                inverted.append(first.lineno)

    assert not inverted, f"Inverted tcgen05_fence_before before fence_view_async_tmem_load at lines: {inverted}"


def test_sm100_bwd_intra_epilogue_dkt_has_tcgen05_fence_pair():
    """epilogue_dkt_scaled must bracket its TMEM load with tcgen05_fence_after and tcgen05_fence_before."""
    tree = _parse("cula/ops/kda/sm100/bwd_intra.py")
    fn = _find_function(tree, "epilogue_dkt_scaled")
    calls = [_call_name(stmt.value) for stmt in fn.body if isinstance(stmt, ast.Expr | ast.Assign)]
    after_idx = calls.index("tcgen05_fence_after")
    load_idx = calls.index("tmem_ld_x16")
    wait_idx = calls.index("fence_view_async_tmem_load")
    before_idx = calls.index("tcgen05_fence_before")
    assert after_idx < load_idx < wait_idx < before_idx


def test_sm90_async_proxy_fence_precedes_compute_barrier():
    """Generic SMEM writes must be fenced before bar.sync prior to leader mbarrier_arrive."""
    for rel_path in ("cula/ops/kda/sm90/k2.py", "cula/ops/kda/sm90/cp/pre_scan.py"):
        tree = _parse(rel_path)
        reversed_sites = []
        for node in ast.walk(tree):
            body = getattr(node, "body", None)
            if not isinstance(body, list):
                continue
            for first, second in zip(body, body[1:]):
                if (
                    isinstance(first, ast.Expr)
                    and isinstance(second, ast.Expr)
                    and _call_name(first.value) == "barrier"
                    and _call_name(second.value) == "fence_view_async_shared"
                ):
                    reversed_sites.append(first.lineno)
        assert not reversed_sites, f"{rel_path}: barrier precedes fence_view_async_shared at lines {reversed_sites}"


def test_sm90_bwd_wy_dg_part1_waits_for_gmem_and_part2_checks_full_chunk():
    """Part 1 TMA store must wait for GMEM completion (read=False) before Part 2 TMA reduce_add."""
    source = (REPO_ROOT / "cula/ops/kda/sm90/bwd_wy_dqkg.py").read_text()
    assert "cp_async_bulk_wait_group(0, read=False)" in source
    assert "if chunk_row_base + Int32(BT) <= T:" not in source


def test_mtp_conv_announce_uses_acq_rel_and_warp_sync():
    """Cross-CTA conv_state handoff must use acq_rel GPU-scope atomic bracketed by sync_warp."""
    tree = _parse("cula/ops/kda/decode/mtp_conv.py")
    fn = _find_function(tree, "_announce_qk_read_complete")

    sync_lines = [node.lineno for node in ast.walk(fn) if isinstance(node, ast.Call) and _call_name(node) == "sync_warp"]
    atomic_calls = [node for node in ast.walk(fn) if isinstance(node, ast.Call) and _call_name(node) == "atomic_add"]
    assert len(atomic_calls) == 1
    atomic_call = atomic_calls[0]
    sem_kw = next((kw.value for kw in atomic_call.keywords if kw.arg == "sem"), None)
    assert isinstance(sem_kw, ast.Constant) and sem_kw.value == "acq_rel"
    assert any(line < atomic_call.lineno for line in sync_lines), "missing sync_warp before atomic_add"
    assert any(line > atomic_call.lineno for line in sync_lines), "missing sync_warp after atomic_add"


def test_lightning_sm100_prefill_waits_on_load_k_pipeline():
    """CUDA warps must wait on load_k_pipeline before reading sK via LdMatrix."""
    source = (REPO_ROOT / "cula/ops/lightning/prefill_sm100.py").read_text()
    assert "load_k_pipeline.consumer_wait(" in source
    assert "k_stage_offset" not in source


def test_sm100_intra_and_akk_inv_use_explicit_stream():
    """Standalone SM100 intra and inverse wrappers must launch on the current CUDA stream."""
    for rel_path in ("cula/ops/kda/sm100/intra_fused.py", "cula/ops/kda/sm100/akk_inv_tf32.py"):
        source = (REPO_ROOT / rel_path).read_text()
        assert "cuda.CUstream(" in source
        assert "torch.cuda.current_stream(" in source


def test_sm100_cp_merge_derives_m_tiles_from_k():
    """SM100 CP merge must derive M_TILES from self.K instead of hardcoding 2."""
    source = (REPO_ROOT / "cula/ops/kda/sm100/cp/merge.py").read_text()
    assert "M_TILES: cutlass.Constexpr[int] = 2" not in source
    assert "warp_rows: cutlass.Constexpr[int] = self.K // 4" in source


def test_select_small_blocks_per_state_always_divides_v_tiles():
    """_select_small_blocks_per_state must return a divisor of V // TILE_V_SMALL."""
    tree = _parse("cula/ops/kda/decode/cute.py")
    fn = _find_function(tree, "_select_small_blocks_per_state")
    ns = {
        "TILE_V_SMALL": 16,
        "N4_NUM_BLOCKS_PER_STATE_SMALL": 4,
        "MICRO_BATCH_NH_THRESHOLD": 512,
        "NUM_BLOCKS_PER_STATE_SMALL": 8,
    }
    code = compile(ast.Module(body=[fn], type_ignores=[]), "cute.py", "exec")
    exec(code, ns)
    selector = ns["_select_small_blocks_per_state"]

    for V in (32, 64, 96, 128, 160, 192, 224, 256):
        num_tiles = V // 16
        for N in (1, 4, 8, 64):
            for H in (1, 8, 32):
                blocks = selector(N, H, H, V)
                assert 1 <= blocks <= num_tiles
                assert num_tiles % blocks == 0, f"V={V}, N={N}, H={H}: {blocks} does not divide {num_tiles}"


def test_sm100_gk_smem_release_fences_and_syncs_warp():
    """In-place sGK_smem generic writes must fence_proxy and sync_warp before gk_h.release()."""
    for rel_path in ("cula/ops/kda/sm100/delta_h.py", "cula/ops/kda/sm100/cp/pre_scan.py"):
        tree = _parse(rel_path)
        found = False
        for node in ast.walk(tree):
            body = getattr(node, "body", None)
            if not isinstance(body, list):
                continue
            for a, b, c in zip(body, body[1:], body[2:]):
                if (
                    isinstance(a, ast.Expr)
                    and isinstance(b, ast.Expr)
                    and isinstance(c, ast.Expr)
                    and _call_name(a.value) == "fence_proxy"
                    and _call_name(b.value) == "sync_warp"
                    and isinstance(c.value, ast.Call)
                    and isinstance(c.value.func, ast.Attribute)
                    and isinstance(c.value.func.value, ast.Name)
                    and c.value.func.value.id == "gk_h"
                    and c.value.func.attr == "release"
                ):
                    found = True
        assert found, f"{rel_path}: missing fence_proxy + sync_warp before gk_h.release()"


def test_sm100_dvb_reuse_wait_precedes_mma_fence():
    """Each V tile must reacquire and fence the shared TMEM slot before overwriting it."""
    tree = _parse("cula/ops/kda/sm100/bwd_wy_dqkg.py")
    for loop in ast.walk(tree):
        if not isinstance(loop, ast.For) or ast.unparse(loop.target) != "v_iter":
            continue
        calls = [ast.unparse(s.value.func) for s in loop.body if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call)]
        if "pipeline_mma_dvb.producer_acquire" in calls:
            start = calls.index("pipeline_mma_dvb.producer_acquire")
            mma = calls.index("mma_ws_ss_m64n64_mn_mn_call", start)
            assert "tcgen05_fence_after" in calls[start + 1 : mma]
            return
    raise AssertionError("Missing dvb producer acquire in the V loop")


def test_sm90_prescan_warp_sync_before_m_overwrite():
    """The end-of-iteration barrier is too late for the transposed M read."""
    kernel = _find_function(_parse("cula/ops/kda/sm90/cp/pre_scan.py"), "pre_scan_kernel")
    reads = [
        node.lineno
        for node in ast.walk(kernel)
        if isinstance(node, ast.Name) and node.id == "sM_k" and isinstance(node.ctx, ast.Load)
    ]
    writes = [
        node.lineno
        for node in ast.walk(kernel)
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store) and ast.unparse(node.value) == "tCsM"
    ]
    last_read = max(reads)
    overwrite = min(line for line in writes if line > last_read)
    assert any(_call_name(node) == "sync_warp" and last_read < node.lineno < overwrite for node in ast.walk(kernel))


def test_sm100_accumulator_readers_fence_both_sides():
    """A load wait alone cannot order TMEM accesses across warps."""
    for path, pipelines in (
        ("kda/sm100/fwd_o.py", {"acc_done_C"}),
        ("kda/sm100/delta_h.py", {"wh_done_C", "kv_done_C"}),
        ("kda/sm100/cp/pre_scan.py", {"wh_done_C", "kv_done_C"}),
        ("lightning/prefill_sm100.py", {"kv_consumer", "mma_s0_consumer", "o_intra_consumer", "o_inter_consumer"}),
    ):
        tree = _parse(f"cula/ops/{path}")
        seen = set()
        for node in ast.walk(tree):
            body = getattr(node, "body", None)
            if not isinstance(body, list):
                continue
            for i, stmt in enumerate(body):
                if not isinstance(stmt, ast.Assign) or _call_name(stmt.value) != "wait_and_advance":
                    continue
                pipeline = ast.unparse(stmt.value.func.value)
                if pipeline not in pipelines:
                    continue
                seen.add(pipeline)
                handle = ast.unparse(stmt.targets[0])
                calls = [
                    ast.unparse(s.value.func)
                    for s in body[i + 1 :]
                    if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call)
                ]
                calls = calls[: calls.index(f"{handle}.release")]
                assert calls[0] == "tcgen05_fence_after", (path, stmt.lineno)
                waits = [j for j, call in enumerate(calls) if call == "cute.arch.fence_view_async_tmem_load"]
                assert waits and "tcgen05_fence_before" in calls[max(waits) + 1 :], (path, stmt.lineno)
        assert seen == pipelines
