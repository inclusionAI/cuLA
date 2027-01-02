# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import random
import subprocess
import sys
import threading
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import pytest
import torch

from cula.gdn import (
    CPMode,
    NotSplittableError,
    chunk_gated_delta_rule,
    get_sm90_gdn_prefill_backend,
    get_sm90_gdn_prefill_backend_identity,
    is_sm90_gdn_prefill_available,
    warmup_sm90_gdn,
)
from cula.ops.gdn.sm90 import (
    HEAD_SIZE,
    MAX_SEQUENCES,
    SM90_BACKEND_ID,
    VALUE_SIZE,
    cp_driver,
)
from cula.ops.gdn.sm90 import prefill as sm90_prefill
from cula.ops.gdn.sm90.prefill import _compiled

_OUTPUT_RTOL = 0.015
_OUTPUT_ATOL = 0.005
_OUTPUT_REL_L2 = 0.015
_STATE_RTOL = 0.002
_STATE_ATOL = 0.005


@dataclass(frozen=True)
class _Case:
    case_id: str
    lengths: tuple[int, ...]
    q_heads: int
    v_heads: int
    has_g: bool
    has_beta: bool
    initial_state: bool
    output_final_state: bool


_CASES = (
    _Case("mha-single-token", (1,), 16, 16, True, True, False, False),
    _Case("mha-tail-and-init", (65, 1), 16, 16, True, True, True, True),
    _Case("mha-ragged-pack", (1, 63, 64, 65), 8, 8, True, True, False, True),
    _Case("mha-no-g", (65, 63), 8, 8, False, True, True, True),
    _Case("mha-no-beta", (65,), 8, 8, True, False, True, False),
    _Case("mha-no-g-no-beta", (70,), 4, 4, False, False, False, True),
    _Case("mha-max-lpt32", (1,) * MAX_SEQUENCES, 8, 8, True, True, False, True),
    _Case("mha-linear-n35", (3,) * 35, 4, 4, True, True, True, True),
    _Case("gva2-packed-tails", (1, 63, 65, 2), 16, 32, True, True, False, True),
    _Case("gva3-qwen-single", (130,), 16, 48, True, True, True, True),
    _Case("gva3-qwen-packed", (17, 64, 129, 63), 16, 48, True, True, True, True),
    _Case("gva3-tp4-small", (65, 128), 4, 12, True, True, False, True),
    _Case("gva4-init", (70,), 16, 64, True, True, True, True),
)


def _is_supported_sm90() -> bool:
    return is_sm90_gdn_prefill_available()


requires_sm90 = pytest.mark.skipif(
    not _is_supported_sm90(),
    reason="requires SM90a GPU and supported nvidia-cutlass-dsl range",
)


def _assert_finite(name: str, tensor: torch.Tensor) -> None:
    assert bool(torch.isfinite(tensor).all()), f"{name} contains NaN or Inf"


def _assert_output_close(got: torch.Tensor, ref: torch.Tensor) -> None:
    got_f = got.float()
    ref_f = ref.float()
    torch.testing.assert_close(got_f, ref_f, rtol=_OUTPUT_RTOL, atol=_OUTPUT_ATOL)
    ref_norm = float(torch.linalg.vector_norm(ref_f))
    if ref_norm > 1e-4:
        rel_l2 = float(torch.linalg.vector_norm(got_f - ref_f)) / ref_norm
        assert rel_l2 <= _OUTPUT_REL_L2, f"output relative L2 error {rel_l2:.5f} exceeds {_OUTPUT_REL_L2}"


@torch.inference_mode()
def _tokenwise_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor | None,
    *,
    cu_seqlens: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None = None,
    initial_state_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent pure-PyTorch FP64 tokenwise GDN v1 reference."""
    total_tokens, hq, d = q.shape
    hv = v.shape[1]
    group = hv // hq
    offsets = [int(x) for x in cu_seqlens.detach().cpu().tolist()]
    num_seqs = len(offsets) - 1

    qf = q.float().double()
    kf = k.float().double()
    vf = v.float().double()
    gf = torch.zeros((total_tokens, hv), dtype=torch.float64, device=q.device) if g is None else g.double()
    bf = torch.ones((total_tokens, hv), dtype=torch.float64, device=q.device) if beta is None else beta.double()

    init_idx = None if initial_state_indices is None else [int(x) for x in initial_state_indices.detach().cpu().tolist()]

    out = torch.empty((total_tokens, hv, d), dtype=torch.float64, device=q.device)
    final_states = torch.empty((num_seqs, hv, d, d), dtype=torch.float64, device=q.device)

    for s in range(num_seqs):
        start, end = offsets[s], offsets[s + 1]
        if initial_state is not None:
            if init_idx is not None:
                slot = init_idx[s]
                state = (
                    torch.zeros((hv, d, d), dtype=torch.float64, device=q.device)
                    if slot < 0
                    else initial_state[slot].double().clone()
                )
            else:
                state = initial_state[s].double().clone()
        else:
            state = torch.zeros((hv, d, d), dtype=torch.float64, device=q.device)

        for t in range(start, end):
            qt = qf[t].repeat_interleave(group, dim=0)  # [Hv, D]
            kt = kf[t].repeat_interleave(group, dim=0)  # [Hv, D]
            vt = vf[t]  # [Hv, D]
            alpha = torch.exp(gf[t]).unsqueeze(-1).unsqueeze(-1)  # [Hv, 1, 1]
            bt = bf[t].unsqueeze(-1)  # [Hv, 1]

            state = state * alpha
            sk = torch.einsum("hvk,hk->hv", state, kt)
            u = bt * (vt - sk)
            state = state + torch.einsum("hv,hk->hvk", u, kt)
            out[t] = scale * torch.einsum("hvk,hk->hv", state, qt)

        final_states[s] = state

    return out.to(torch.bfloat16), final_states.to(torch.float32)


def _make_inputs(
    lengths: tuple[int, ...],
    *,
    q_heads: int = 16,
    v_heads: int = 48,
    has_g: bool = True,
    has_beta: bool = True,
    initial_state: bool = False,
    g_scale: float = 0.08,
    seed: int = 20261229,
    cu_dtype: torch.dtype = torch.int64,
    gen_device: str = "cpu",
) -> dict[str, torch.Tensor | None]:
    gen = torch.Generator(device=gen_device).manual_seed(seed)
    rng = dict(generator=gen, device=gen_device)
    total_tokens = sum(lengths)
    q = (torch.randn((total_tokens, q_heads, HEAD_SIZE), **rng) * 0.08).to(torch.bfloat16).cuda()
    k = (torch.randn((total_tokens, q_heads, HEAD_SIZE), **rng) * 0.06).to(torch.bfloat16).cuda()
    v = (torch.randn((total_tokens, v_heads, VALUE_SIZE), **rng) * 0.1).to(torch.bfloat16).cuda()
    g = (-torch.rand((total_tokens, v_heads), dtype=torch.float32, **rng) * g_scale).cuda() if has_g else None
    beta = (torch.rand((total_tokens, v_heads), dtype=torch.float32, **rng) * 0.8 + 0.05).cuda() if has_beta else None

    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    cu_seqlens = torch.tensor(offsets, dtype=cu_dtype, device="cuda")

    init_s = None
    if initial_state:
        init_s = (torch.randn((len(lengths), v_heads, VALUE_SIZE, HEAD_SIZE), dtype=torch.float32, **rng) * 0.02).cuda()
    return {
        "q": q,
        "k": k,
        "v": v,
        "g": g,
        "beta": beta,
        "cu_seqlens": cu_seqlens,
        "initial_state": init_s,
    }


def test_metadata_and_availability_non_cuda() -> None:
    assert get_sm90_gdn_prefill_backend() == "dsl"
    assert get_sm90_gdn_prefill_backend_identity() == SM90_BACKEND_ID
    assert is_sm90_gdn_prefill_available("cpu") is False
    assert is_sm90_gdn_prefill_available(torch.device("cpu")) is False


def test_lazy_import_and_no_direct_private_mlir() -> None:
    code = "import sys, cula.gdn; assert 'cutlass' not in sys.modules"
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

    ops_root = Path(__file__).resolve().parents[1] / "cula" / "ops" / "gdn"
    for py_file in ops_root.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("cutlass._mlir"), f"direct _mlir import in {py_file}"
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                assert not module.startswith("cutlass._mlir"), f"direct _mlir import in {py_file}"


@requires_sm90
@pytest.mark.parametrize("case", _CASES, ids=lambda c: c.case_id)
def test_correctness_matrix(case: _Case) -> None:
    inp = _make_inputs(
        case.lengths,
        q_heads=case.q_heads,
        v_heads=case.v_heads,
        has_g=case.has_g,
        has_beta=case.has_beta,
        initial_state=case.initial_state,
    )
    scale = HEAD_SIZE**-0.5
    ref_out, ref_state = _tokenwise_reference(
        inp["q"],
        inp["k"],
        inp["v"],
        inp["g"],
        inp["beta"],
        cu_seqlens=inp["cu_seqlens"],
        scale=scale,
        initial_state=inp["initial_state"],
    )
    res = chunk_gated_delta_rule(
        inp["q"],
        inp["k"],
        inp["v"],
        g=inp["g"],
        beta=inp["beta"],
        scale=scale,
        initial_state=inp["initial_state"],
        output_final_state=case.output_final_state,
        cu_seqlens=inp["cu_seqlens"],
        use_intracard_cp=False,
    )
    if case.output_final_state:
        assert isinstance(res, tuple) and len(res) == 2
        out, state = res
        _assert_finite("final_state", state)
        torch.testing.assert_close(state, ref_state, rtol=_STATE_RTOL, atol=_STATE_ATOL)
    else:
        assert isinstance(res, torch.Tensor)
        out = res
    _assert_finite("output", out)
    _assert_output_close(out, ref_out)


@requires_sm90
@pytest.mark.parametrize("g_val", [-5.0, -20.0, -50.0])
def test_adversarial_extreme_decay(g_val: float) -> None:
    inp = _make_inputs((70, 65), q_heads=8, v_heads=24, initial_state=True, seed=901)
    assert inp["g"] is not None
    inp["g"].fill_(g_val)
    scale = HEAD_SIZE**-0.5
    ref_out, ref_state = _tokenwise_reference(
        inp["q"],
        inp["k"],
        inp["v"],
        inp["g"],
        inp["beta"],
        cu_seqlens=inp["cu_seqlens"],
        scale=scale,
        initial_state=inp["initial_state"],
    )
    out, state = chunk_gated_delta_rule(
        inp["q"],
        inp["k"],
        inp["v"],
        g=inp["g"],
        beta=inp["beta"],
        scale=scale,
        initial_state=inp["initial_state"],
        output_final_state=True,
        cu_seqlens=inp["cu_seqlens"],
        validate_inputs=True,
    )
    _assert_finite("output", out)
    _assert_finite("final_state", state)
    _assert_output_close(out, ref_out)
    torch.testing.assert_close(state, ref_state, rtol=_STATE_RTOL, atol=_STATE_ATOL)


@requires_sm90
def test_state_continuation_and_redzones() -> None:
    inp = _make_inputs((195,), q_heads=8, v_heads=24, initial_state=True, seed=123)
    scale = HEAD_SIZE**-0.5
    full_out, full_state = chunk_gated_delta_rule(
        inp["q"],
        inp["k"],
        inp["v"],
        g=inp["g"],
        beta=inp["beta"],
        scale=scale,
        initial_state=inp["initial_state"],
        output_final_state=True,
        cu_seqlens=inp["cu_seqlens"],
    )

    split = 77
    cu1 = torch.tensor([0, split], dtype=torch.int32, device="cuda")
    cu2 = torch.tensor([0, 195 - split], dtype=torch.int32, device="cuda")

    guard_o = torch.full((split + 128, 24, VALUE_SIZE), -123.0, dtype=torch.bfloat16, device="cuda")
    out1_buf = guard_o[64 : 64 + split]
    guard_s = torch.full((3, 24, VALUE_SIZE, HEAD_SIZE), -98765.0, dtype=torch.float32, device="cuda")
    st1_buf = guard_s[1:2]

    out1, st1 = chunk_gated_delta_rule(
        inp["q"][:split].contiguous(),
        inp["k"][:split].contiguous(),
        inp["v"][:split].contiguous(),
        g=inp["g"][:split].contiguous(),
        beta=inp["beta"][:split].contiguous(),
        scale=scale,
        initial_state=inp["initial_state"],
        output_final_state=True,
        cu_seqlens=cu1,
        output=out1_buf,
        output_state=st1_buf,
    )
    assert out1.data_ptr() == out1_buf.data_ptr()
    assert st1.data_ptr() == st1_buf.data_ptr()
    assert bool((guard_o[:64] == -123.0).all()) and bool((guard_o[64 + split :] == -123.0).all())
    assert bool((guard_s[0] == -98765.0).all()) and bool((guard_s[2] == -98765.0).all())

    out2, st2 = chunk_gated_delta_rule(
        inp["q"][split:].contiguous(),
        inp["k"][split:].contiguous(),
        inp["v"][split:].contiguous(),
        g=inp["g"][split:].contiguous(),
        beta=inp["beta"][split:].contiguous(),
        scale=scale,
        initial_state=st1,
        output_final_state=True,
        cu_seqlens=cu2,
    )
    cat_out = torch.cat([out1, out2], dim=0)
    _assert_output_close(cat_out, full_out)
    torch.testing.assert_close(st2, full_state, rtol=_STATE_RTOL, atol=_STATE_ATOL)


@requires_sm90
def test_paged_state_pools_and_sentinel() -> None:
    inp = _make_inputs((65, 33, 128), q_heads=4, v_heads=12, seed=444, cu_dtype=torch.int32)
    pool_size = 5
    pool = (torch.randn((pool_size, 12, VALUE_SIZE, HEAD_SIZE), device="cuda", dtype=torch.float32) * 0.02).contiguous()
    pool_before = pool.clone()
    init_idx = torch.tensor([2, -1, 0], dtype=torch.int32, device="cuda")
    final_idx = torch.tensor([2, 4, -1], dtype=torch.int32, device="cuda")
    scale = HEAD_SIZE**-0.5

    ref_out, ref_state = _tokenwise_reference(
        inp["q"],
        inp["k"],
        inp["v"],
        inp["g"],
        inp["beta"],
        cu_seqlens=inp["cu_seqlens"],
        scale=scale,
        initial_state=pool_before,
        initial_state_indices=init_idx,
    )

    out, out_pool = chunk_gated_delta_rule(
        inp["q"],
        inp["k"],
        inp["v"],
        g=inp["g"],
        beta=inp["beta"],
        scale=scale,
        initial_state=pool,
        output_final_state=True,
        output_state=pool,
        initial_state_indices=init_idx,
        final_state_indices=final_idx,
        cu_seqlens=inp["cu_seqlens"],
        validate_inputs=True,
    )
    assert out_pool.data_ptr() == pool.data_ptr()
    _assert_output_close(out, ref_out)
    torch.testing.assert_close(pool[2], ref_state[0], rtol=_STATE_RTOL, atol=_STATE_ATOL)
    torch.testing.assert_close(pool[4], ref_state[1], rtol=_STATE_RTOL, atol=_STATE_ATOL)
    # Untouched slots remain unchanged
    torch.testing.assert_close(pool[0], pool_before[0])
    torch.testing.assert_close(pool[1], pool_before[1])
    torch.testing.assert_close(pool[3], pool_before[3])

    # Cross-sequence swap conflict in same pool rejected by validate_inputs=True
    with pytest.raises(ValueError, match="cross-sequence state slot conflict"):
        chunk_gated_delta_rule(
            inp["q"],
            inp["k"],
            inp["v"],
            g=inp["g"],
            beta=inp["beta"],
            initial_state=pool,
            output_final_state=True,
            output_state=pool,
            initial_state_indices=torch.tensor([0, 1, -1], dtype=torch.int32, device="cuda"),
            final_state_indices=torch.tensor([1, 0, -1], dtype=torch.int32, device="cuda"),
            cu_seqlens=inp["cu_seqlens"],
            validate_inputs=True,
        )


@requires_sm90
def test_strided_3d_views() -> None:
    total_tokens = 135
    hq, hv = 8, 24
    fused = (torch.randn((total_tokens, hq * 2 + hv, HEAD_SIZE), device="cuda") * 0.06).to(torch.bfloat16)
    q = fused[:, :hq, :]
    k = fused[:, hq : 2 * hq, :]
    v = fused[:, 2 * hq :, :]
    assert not q.is_contiguous() and not k.is_contiguous() and not v.is_contiguous()
    g = -torch.rand((total_tokens, hv), device="cuda", dtype=torch.float32) * 0.05
    beta = torch.rand((total_tokens, hv), device="cuda", dtype=torch.float32) * 0.5
    cu = torch.tensor([0, 65, total_tokens], dtype=torch.int32, device="cuda")

    out_strided, st_strided = chunk_gated_delta_rule(
        q, k, v, g=g, beta=beta, output_final_state=True, cu_seqlens=cu, use_intracard_cp=False
    )
    out_contig, st_contig = chunk_gated_delta_rule(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        g=g,
        beta=beta,
        output_final_state=True,
        cu_seqlens=cu,
        use_intracard_cp=False,
    )
    torch.testing.assert_close(out_strided.float(), out_contig.float(), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(st_strided, st_contig, rtol=1e-4, atol=1e-4)


@requires_sm90
def test_reject_overlapping_output_buffers() -> None:
    # Exact regression for PR #108 review P2: aliased output & output_state views
    t, h = 256, 1
    q = (torch.randn((t, h, HEAD_SIZE), device="cuda") * 0.05).to(torch.bfloat16)
    k = (torch.randn((t, h, HEAD_SIZE), device="cuda") * 0.05).to(torch.bfloat16)
    v = (torch.randn((t, h, HEAD_SIZE), device="cuda") * 0.05).to(torch.bfloat16)
    cu = torch.tensor([0, t], dtype=torch.int64, device="cuda")
    output_state = torch.empty((1, h, VALUE_SIZE, HEAD_SIZE), dtype=torch.float32, device="cuda")
    aliased_output = output_state.view(torch.bfloat16).view(t, h, HEAD_SIZE)

    with pytest.raises(ValueError, match="output and output_state must not overlap"):
        chunk_gated_delta_rule(
            q,
            k,
            v,
            cu_seqlens=cu,
            output_final_state=True,
            output=aliased_output,
            output_state=output_state,
        )

    with pytest.raises(ValueError, match="output must not overlap read-only tensor q"):
        chunk_gated_delta_rule(q, k, v, cu_seqlens=cu, output=q)


@requires_sm90
def test_unsupported_options_and_version_check(monkeypatch: pytest.MonkeyPatch) -> None:
    inp = _make_inputs((32,), q_heads=4, v_heads=4)
    with pytest.raises(NotImplementedError):
        chunk_gated_delta_rule(inp["q"], inp["k"], inp["v"], cu_seqlens=inp["cu_seqlens"], use_qk_l2norm_in_kernel=True)
    with pytest.raises(NotImplementedError):
        chunk_gated_delta_rule(inp["q"], inp["k"], inp["v"], cu_seqlens=inp["cu_seqlens"], checkpoint_every_n_tokens=64)
    with pytest.raises(NotImplementedError):
        chunk_gated_delta_rule(
            inp["q"],
            inp["k"],
            inp["v"][:, :2, :].contiguous(),
            cu_seqlens=inp["cu_seqlens"],
        )

    # Unsupported CuTeDSL version fails cleanly
    import cula.gdn.prefill as pub

    monkeypatch.setattr(pub, "_supported_cutlass_dsl_version", lambda: None)
    monkeypatch.setattr(pub, "_installed_cutlass_dsl_version", lambda: "4.5.1")
    with pytest.raises(RuntimeError, match="nvidia-cutlass-dsl>=4.6.2,<4.9"):
        chunk_gated_delta_rule(inp["q"], inp["k"], inp["v"], cu_seqlens=inp["cu_seqlens"])


@requires_sm90
@pytest.mark.parametrize("q_heads,v_heads,length", [(4, 4, 513), (4, 12, 1025)])
def test_intracard_cp_matches_serial(q_heads: int, v_heads: int, length: int) -> None:
    inp = _make_inputs((length,), q_heads=q_heads, v_heads=v_heads, initial_state=True, seed=777)
    scale = HEAD_SIZE**-0.5
    out_serial, st_serial = chunk_gated_delta_rule(
        inp["q"],
        inp["k"],
        inp["v"],
        g=inp["g"],
        beta=inp["beta"],
        scale=scale,
        initial_state=inp["initial_state"],
        output_final_state=True,
        cu_seqlens=inp["cu_seqlens"],
        use_intracard_cp=CPMode.OFF,
    )
    out_cp, st_cp = chunk_gated_delta_rule(
        inp["q"],
        inp["k"],
        inp["v"],
        g=inp["g"],
        beta=inp["beta"],
        scale=scale,
        initial_state=inp["initial_state"],
        output_final_state=True,
        cu_seqlens=inp["cu_seqlens"],
        use_intracard_cp=CPMode.FORCE,
    )
    _assert_output_close(out_cp, out_serial)
    torch.testing.assert_close(st_cp, st_serial, rtol=_STATE_RTOL, atol=_STATE_ATOL)

    # NotSplittableError on N > 1 or T <= 64
    inp_short = _make_inputs((64,), q_heads=4, v_heads=4)
    with pytest.raises(NotSplittableError):
        chunk_gated_delta_rule(
            inp_short["q"], inp_short["k"], inp_short["v"], cu_seqlens=inp_short["cu_seqlens"], use_intracard_cp=True
        )
    inp_multi = _make_inputs((65, 65), q_heads=4, v_heads=4)
    with pytest.raises(NotSplittableError):
        chunk_gated_delta_rule(
            inp_multi["q"], inp_multi["k"], inp_multi["v"], cu_seqlens=inp_multi["cu_seqlens"], use_intracard_cp=True
        )


@requires_sm90
def test_cuda_graph_capture_and_replay() -> None:
    warmup_sm90_gdn(num_q_heads=4, num_v_heads=12, cu_seqlens_dtype=torch.int32, max_tokens=512)
    inp = _make_inputs((65, 70), q_heads=4, v_heads=12, initial_state=True, cu_dtype=torch.int32, seed=888)
    out = torch.empty((135, 12, VALUE_SIZE), dtype=torch.bfloat16, device="cuda")
    st = torch.empty((2, 12, VALUE_SIZE, HEAD_SIZE), dtype=torch.float32, device="cuda")

    ref_out, ref_st = chunk_gated_delta_rule(
        inp["q"],
        inp["k"],
        inp["v"],
        g=inp["g"],
        beta=inp["beta"],
        initial_state=inp["initial_state"],
        output_final_state=True,
        cu_seqlens=inp["cu_seqlens"],
        use_intracard_cp=False,
    )

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        # Warmup once on capture stream
        chunk_gated_delta_rule(
            inp["q"],
            inp["k"],
            inp["v"],
            g=inp["g"],
            beta=inp["beta"],
            initial_state=inp["initial_state"],
            output_final_state=True,
            cu_seqlens=inp["cu_seqlens"],
            output=out,
            output_state=st,
            use_intracard_cp=False,
        )
        torch.cuda.current_stream().synchronize()
        out.zero_()
        st.zero_()
        with torch.cuda.graph(graph, stream=stream):
            chunk_gated_delta_rule(
                inp["q"],
                inp["k"],
                inp["v"],
                g=inp["g"],
                beta=inp["beta"],
                initial_state=inp["initial_state"],
                output_final_state=True,
                cu_seqlens=inp["cu_seqlens"],
                output=out,
                output_state=st,
                use_intracard_cp=False,
            )

    # Clear eager workspace before replay to prove graph owns its own scratch pool
    sm90_prefill.clear_workspace()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out.float(), ref_out.float(), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(st, ref_st, rtol=1e-4, atol=1e-4)


@requires_sm90
def test_multistream_and_multithread_concurrency() -> None:
    streams = [torch.cuda.Stream() for _ in range(3)]
    cases = [
        _make_inputs((65, 33), q_heads=4, v_heads=12, initial_state=True, seed=101),
        _make_inputs((129,), q_heads=4, v_heads=12, initial_state=True, seed=202),
        _make_inputs((17, 64, 45), q_heads=4, v_heads=12, initial_state=False, seed=303),
    ]
    refs = [
        chunk_gated_delta_rule(
            c["q"],
            c["k"],
            c["v"],
            g=c["g"],
            beta=c["beta"],
            initial_state=c["initial_state"],
            output_final_state=True,
            cu_seqlens=c["cu_seqlens"],
            use_intracard_cp=False,
        )
        for c in cases
    ]
    torch.cuda.synchronize()

    results: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(cases)
    errors: list[BaseException] = []

    def _worker(idx: int) -> None:
        try:
            with torch.cuda.stream(streams[idx]):
                c = cases[idx]
                for _ in range(4):
                    results[idx] = chunk_gated_delta_rule(
                        c["q"],
                        c["k"],
                        c["v"],
                        g=c["g"],
                        beta=c["beta"],
                        initial_state=c["initial_state"],
                        output_final_state=True,
                        cu_seqlens=c["cu_seqlens"],
                        use_intracard_cp=False,
                    )
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(len(cases))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    torch.cuda.synchronize()
    assert not errors, errors
    for idx, (ref_o, ref_s) in enumerate(refs):
        got = results[idx]
        assert got is not None
        torch.testing.assert_close(got[0].float(), ref_o.float(), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(got[1], ref_s, rtol=1e-4, atol=1e-4)


@requires_sm90
def test_zero_host_sync_fast_path() -> None:
    # Warm each specialization before profiling fresh tensors, including the LPT metadata launch.
    fresh_list = []
    for n in (1, 10, 20):
        lengths = (64,) if n == 1 else _packed_lengths(n, "random")
        heads = 4 if n == 1 else 64
        kwargs = dict(q_heads=heads, v_heads=heads, cu_dtype=torch.int32 if n == 1 else torch.int64, gen_device="cuda")
        chunk_gated_delta_rule(**_make_inputs(lengths, **kwargs))
        fresh_list.append(_make_inputs(lengths, seed=600 + n, **kwargs))
    forbidden = {"aten::_local_scalar_dense", "aten::_to_copy", "aten::item"}
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        for fresh in fresh_list:
            chunk_gated_delta_rule(**fresh)
    ops = {evt.key for evt in prof.key_averages()}
    assert not (ops & forbidden), f"unexpected host-sync ops: {ops & forbidden}"
    assert len(_compiled) > 0


@requires_sm90
@pytest.mark.parametrize(
    ("q_heads", "v_heads", "length", "with_gates"),
    [
        (4, 12, 1057, True),
        (16, 48, 2055, True),
        (4, 12, 1029, False),
    ],
)
def test_split_output_matches_reference(q_heads: int, v_heads: int, length: int, with_gates: bool) -> None:
    inp = _make_inputs((length,), q_heads=q_heads, v_heads=v_heads, initial_state=True, seed=901)
    g = inp["g"] if with_gates else None
    beta = inp["beta"] if with_gates else None
    scale = HEAD_SIZE**-0.5

    ref_out, ref_st = _tokenwise_reference(
        inp["q"],
        inp["k"],
        inp["v"],
        g,
        beta,
        cu_seqlens=inp["cu_seqlens"],
        scale=scale,
        initial_state=inp["initial_state"],
    )
    out, st = chunk_gated_delta_rule(
        inp["q"],
        inp["k"],
        inp["v"],
        g=g,
        beta=beta,
        scale=scale,
        initial_state=inp["initial_state"],
        output_final_state=True,
        cu_seqlens=inp["cu_seqlens"],
        use_intracard_cp=CPMode.OFF,
    )
    _assert_output_close(out, ref_out)
    torch.testing.assert_close(st, ref_st, rtol=_STATE_RTOL, atol=_STATE_ATOL)


@requires_sm90
def test_intracard_cp_paged_sentinel_and_auto_low_head() -> None:
    inp = _make_inputs((1003,), q_heads=4, v_heads=12, initial_state=True, seed=902)
    init_pool = torch.randn((3, 12, VALUE_SIZE, HEAD_SIZE), dtype=torch.float32, device="cuda") * 0.1
    out_pool_ref = torch.zeros((3, 12, VALUE_SIZE, HEAD_SIZE), dtype=torch.float32, device="cuda")
    out_pool_cp = torch.zeros_like(out_pool_ref)
    init_idx = torch.tensor([-1], dtype=torch.int32, device="cuda")
    final_idx = torch.tensor([2], dtype=torch.int32, device="cuda")

    out_ref, _ = chunk_gated_delta_rule(
        inp["q"],
        inp["k"],
        inp["v"],
        g=inp["g"],
        beta=inp["beta"],
        initial_state=init_pool,
        initial_state_indices=init_idx,
        output_state=out_pool_ref,
        final_state_indices=final_idx,
        output_final_state=True,
        cu_seqlens=inp["cu_seqlens"],
        use_intracard_cp=CPMode.OFF,
    )
    out_cp, _ = chunk_gated_delta_rule(
        inp["q"],
        inp["k"],
        inp["v"],
        g=inp["g"],
        beta=inp["beta"],
        initial_state=init_pool,
        initial_state_indices=init_idx,
        output_state=out_pool_cp,
        final_state_indices=final_idx,
        output_final_state=True,
        cu_seqlens=inp["cu_seqlens"],
        use_intracard_cp=CPMode.FORCE,
    )
    _assert_output_close(out_cp, out_ref)
    torch.testing.assert_close(out_pool_cp, out_pool_ref, rtol=_STATE_RTOL, atol=_STATE_ATOL)

    # Low-head CPMode.AUTO path (TP8 Hq=2, Hv=6, T=8192)
    inp_tp8 = _make_inputs((8192,), q_heads=2, v_heads=6, initial_state=True, seed=903)
    o_off, s_off = chunk_gated_delta_rule(
        inp_tp8["q"],
        inp_tp8["k"],
        inp_tp8["v"],
        g=inp_tp8["g"],
        beta=inp_tp8["beta"],
        initial_state=inp_tp8["initial_state"],
        output_final_state=True,
        cu_seqlens=inp_tp8["cu_seqlens"],
        use_intracard_cp=CPMode.OFF,
    )
    o_auto, s_auto = chunk_gated_delta_rule(
        inp_tp8["q"],
        inp_tp8["k"],
        inp_tp8["v"],
        g=inp_tp8["g"],
        beta=inp_tp8["beta"],
        initial_state=inp_tp8["initial_state"],
        output_final_state=True,
        cu_seqlens=inp_tp8["cu_seqlens"],
        use_intracard_cp=CPMode.AUTO,
    )
    _assert_output_close(o_auto, o_off)
    torch.testing.assert_close(s_auto, s_off, rtol=_STATE_RTOL, atol=_STATE_ATOL)


@requires_sm90
def test_cuda_graph_capture_split_output(routes) -> None:
    inp = _make_inputs((1024,), q_heads=4, v_heads=12, initial_state=True, cu_dtype=torch.int32, seed=904)
    graph, result = _capture_prefill(inp)
    if _sm_count() == 78:
        assert routes[-1][0] == "k1k2_state_output"
    for _ in range(2):
        expected = chunk_gated_delta_rule(**inp, output_final_state=True, use_intracard_cp=False)
        _check_replay(graph, result, expected)
        inp["v"].neg_()


@requires_sm90
def test_scale_zero_preserves_exact_zero() -> None:
    inp = _make_inputs((129,), q_heads=4, v_heads=12, initial_state=True, seed=905)
    out, st = chunk_gated_delta_rule(
        inp["q"],
        inp["k"],
        inp["v"],
        g=inp["g"],
        beta=inp["beta"],
        scale=0.0,
        initial_state=inp["initial_state"],
        output_final_state=True,
        cu_seqlens=inp["cu_seqlens"],
    )
    _, ref_st = _tokenwise_reference(
        inp["q"],
        inp["k"],
        inp["v"],
        inp["g"],
        inp["beta"],
        cu_seqlens=inp["cu_seqlens"],
        scale=0.0,
        initial_state=inp["initial_state"],
    )
    assert bool((out == 0).all()), f"scale=0.0 must produce exact zeros, max={float(out.abs().max())}"
    torch.testing.assert_close(st, ref_st, rtol=_STATE_RTOL, atol=_STATE_ATOL)


@pytest.fixture
def routes(monkeypatch):
    """Observe actual dispatch, including the launch recorded during graph capture."""
    seen = []

    def launch(inputs):
        info = sm90_prefill.launch_sm90_gdn_prefill(inputs, return_debug=True)
        seen.append((info.impl, info.cp_partitions))

    monkeypatch.setattr("cula.gdn.prefill._get_launch_sm90_gdn", lambda: launch)
    return seen


def _sm_count() -> int:
    return torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count


def _capture_prefill(inp, *, final=True, mode=CPMode.OFF):
    def run():
        return chunk_gated_delta_rule(**inp, output_final_state=final, use_intracard_cp=mode)

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        stream.synchronize()
        with torch.cuda.graph(graph, stream=stream):
            result = run()
    sm90_prefill.clear_workspace()
    return graph, result


def _check_replay(graph, result, expected):
    # Poison both outputs so a missing ticket or a stale completion counter cannot pass.
    outputs = result if isinstance(result, tuple) else (result,)
    refs = expected if isinstance(expected, tuple) else (expected,)
    for tensor in outputs:
        tensor.fill_(float("nan"))
    graph.replay()
    for tensor, ref in zip(outputs, refs, strict=True):
        torch.testing.assert_close(tensor, ref, rtol=0, atol=0)


@requires_sm90
@pytest.mark.parametrize("hq,hv,tokens,segments", [(16, 48, 4096, 4), (64, 64, 16384, 3)])
def test_staggered_single_sequence(monkeypatch, routes, hq, hv, tokens, segments):
    inp = _make_inputs((tokens,), q_heads=hq, v_heads=hv, initial_state=hq != hv, gen_device="cuda")
    # CPMode.OFF alone still permits both staggered and split execution.
    with monkeypatch.context() as patch:
        patch.setattr(sm90_prefill, "_stagger_plan", lambda *args, **kwargs: None)
        patch.setattr(sm90_prefill, "_select_split_output", lambda *args: False)
        ref, ref_state = chunk_gated_delta_rule(**inp, output_final_state=True, use_intracard_cp=False)
    assert routes[-1][0] == "k1k2_wy"

    out, state = chunk_gated_delta_rule(**inp, output_final_state=True, use_intracard_cp=False)
    # With no public final state the final store aliases the last FP32 checkpoint.
    discarded = chunk_gated_delta_rule(**inp, output_final_state=False, use_intracard_cp=False)
    if _sm_count() == 78:
        assert sm90_prefill._stagger_plan(1, hv, tokens, 78, value_tiles=2) == (segments, 5)
        assert routes[-2:] == [("k1k2_staggered", 1)] * 2
    assert torch.equal(discarded, out)
    _assert_output_close(out, ref)
    torch.testing.assert_close(state, ref_state, rtol=_STATE_RTOL, atol=_STATE_ATOL)


@requires_sm90
def test_staggered_v128_graph_unequal_replay(routes):
    inp = _make_inputs((4096, 4096), q_heads=16, v_heads=48, initial_state=True, gen_device="cuda")
    graph, result = _capture_prefill(inp)
    if _sm_count() == 78:
        assert sm90_prefill._stagger_plan(2, 48, 8192, 78) == (4, 5)
        assert routes[-1][0] == "k1k2_staggered"
    # Unequal chunk counts execute whole chains in round zero. Return to equal
    # counts on the same graph to exercise both transitions of the device predicate.
    for split in (4096, 2500, 4096):
        inp["cu_seqlens"][1:2].fill_(split)
        expected = chunk_gated_delta_rule(**inp, output_final_state=True, use_intracard_cp=False)
        assert torch.equal(chunk_gated_delta_rule(**inp, use_intracard_cp=False), expected[0])
        _check_replay(graph, result, expected)
    plans = list(sm90_prefill._LAUNCH_PLAN_CACHE.values())
    assert len(plans) == 2
    assert all(plan.meta_fn is None and plan.inline_meta is True and plan.control_clear_words == 0 for plan in plans)


@requires_sm90
def test_inline_n2_meta_and_k1_zero_memset_graph_replay(routes) -> None:
    scale = HEAD_SIZE**-0.5
    sm = _sm_count()

    def _single_cached_plan():
        assert len(sm90_prefill._LAUNCH_PLAN_CACHE) == 1
        return next(iter(sm90_prefill._LAUNCH_PLAN_CACHE.values()))

    # 1. fixed-b2-1k (N=2, Hq=Hv=64, T=2048, staggered): int32 & int64 cu_seqlens,
    #    CUDA Graph capture + unequal replay with inline_meta and zero memset.
    for idx, cu_dtype in enumerate((torch.int32, torch.int64)):
        inp = _make_inputs(
            (1024, 1024),
            q_heads=64,
            v_heads=64,
            initial_state=True,
            cu_dtype=cu_dtype,
            gen_device="cuda",
            seed=7100 + idx,
        )
        graph, result = _capture_prefill(inp, final=True)
        if sm == 78:
            assert routes[-1][0] == "k1k2_staggered"
        for step, split in enumerate((1024, 600, 1024)):
            inp["cu_seqlens"][1:2].fill_(split)
            expected = chunk_gated_delta_rule(**inp, output_final_state=True, use_intracard_cp=False)
            if step == 0:
                plan = _single_cached_plan()
                if sm == 78:
                    assert plan.route == sm90_prefill._ROUTE_STAGGERED
                    assert plan.meta_fn is None
                    assert plan.inline_meta is True
                    assert plan.control_clear_words == 0
            assert torch.equal(chunk_gated_delta_rule(**inp, use_intracard_cp=False), expected[0])
            _check_replay(graph, result, expected)
            if step in (0, 1):
                ref_out, ref_state = _tokenwise_reference(**inp, scale=scale)
                _assert_output_close(expected[0], ref_out)
                torch.testing.assert_close(expected[1], ref_state, rtol=_STATE_RTOL, atol=_STATE_ATOL)
        if sm == 78:
            plans = list(sm90_prefill._LAUNCH_PLAN_CACHE.values())
            assert len(plans) == 2
            assert all(plan.meta_fn is None and plan.inline_meta is True and plan.control_clear_words == 0 for plan in plans)

    # 2. fixed-b2-512 (N=2, Hq=Hv=64, T=1024, packed persist): CUDA Graph capture + unequal replay.
    inp_b2_512 = _make_inputs(
        (512, 512),
        q_heads=64,
        v_heads=64,
        initial_state=True,
        cu_dtype=torch.int64,
        gen_device="cuda",
        seed=7200,
    )
    graph, result = _capture_prefill(inp_b2_512, final=True)
    if sm == 78:
        assert routes[-1][0] == "k1k2_packed_persistent"
    for step, split in enumerate((512, 300, 512)):
        inp_b2_512["cu_seqlens"][1:2].fill_(split)
        expected = chunk_gated_delta_rule(**inp_b2_512, output_final_state=True, use_intracard_cp=False)
        if step == 0:
            plan = _single_cached_plan()
            if sm == 78:
                assert plan.route == sm90_prefill._ROUTE_PACKED_PERSIST
                assert plan.meta_fn is None
                assert plan.inline_meta is True
                assert plan.control_clear_words == 0
        assert torch.equal(chunk_gated_delta_rule(**inp_b2_512, use_intracard_cp=False), expected[0])
        _check_replay(graph, result, expected)
        if step in (0, 1):
            ref_out, ref_state = _tokenwise_reference(**inp_b2_512, scale=scale)
            _assert_output_close(expected[0], ref_out)
            torch.testing.assert_close(expected[1], ref_state, rtol=_STATE_RTOL, atol=_STATE_ATOL)
    if sm == 78:
        plans = list(sm90_prefill._LAUNCH_PLAN_CACHE.values())
        assert len(plans) == 2
        assert all(plan.meta_fn is None and plan.inline_meta is True and plan.control_clear_words == 0 for plan in plans)

    # 3. N == 1 zero-memset (k1_clear_stage2_control is True, control_clear_words == 0)
    #    with CUDA Graph capture + multi-replay mutation checks.
    n1_zero_memset_cases = (
        ((1024,), 16, 48, "k1k2_staggered", True, 7301),
        ((4096,), 64, 64, "k1k2_staggered", True, 7302),
        ((1024,), 16, 16, "k1k2_state_output", False, 7303),
    )
    for lengths, hq, hv, expected_impl, sm78_only, seed in n1_zero_memset_cases:
        inp = _make_inputs(lengths, q_heads=hq, v_heads=hv, initial_state=True, gen_device="cuda", seed=seed)
        graph, result = _capture_prefill(inp, final=True)
        if not sm78_only or sm == 78:
            assert routes[-1][0] == expected_impl
        for replay_idx in range(2):
            expected = chunk_gated_delta_rule(**inp, output_final_state=True, use_intracard_cp=False)
            if replay_idx == 0:
                plan = _single_cached_plan()
                if not sm78_only or sm == 78:
                    assert plan.meta_fn is None
                    assert plan.k1_clear_stage2_control is True
                    assert plan.control_clear_words == 0
                ref_out, ref_state = _tokenwise_reference(**inp, scale=scale)
                _assert_output_close(expected[0], ref_out)
                torch.testing.assert_close(expected[1], ref_state, rtol=_STATE_RTOL, atol=_STATE_ATOL)
            _check_replay(graph, result, expected)
            inp["v"].neg_()

    # 4. Self-resetting k1_counter + race-protected exclusions:
    #    - qwen-4k (N=1, Hq=16, Hv=48, T=4096) uses a dedicated self-resetting k1_counter,
    #      so K1 clears Stage 2 control in-kernel with zero eager memset across repeated calls & graph replay.
    sm90_prefill.clear_workspace()
    inp_qwen4k = _make_inputs((4096,), q_heads=16, v_heads=48, initial_state=True, gen_device="cuda", seed=7401)
    graph_q4k, result_q4k = _capture_prefill(inp_qwen4k, final=True)
    for replay_idx in range(2):
        expected_q4k = chunk_gated_delta_rule(**inp_qwen4k, output_final_state=True, use_intracard_cp=False)
        if replay_idx == 0:
            plan_q4k = _single_cached_plan()
            if sm == 78:
                assert routes[-1][0] == "k1k2_staggered"
                assert plan_q4k.k1_clear_stage2_control is True
                assert plan_q4k.control_clear_words == 0
        _check_replay(graph_q4k, result_q4k, expected_q4k)
        inp_qwen4k["v"].neg_()
    _assert_finite("output", expected_q4k[0])
    _assert_finite("final_state", expected_q4k[1])

    #    - N=2 state_output ((512, 512), Hq=Hv=28) requires chunk_starts/chunk_valid_lens from GDNChunkMetaKernel.
    sm90_prefill.clear_workspace()
    inp_so2 = _make_inputs((512, 512), q_heads=28, v_heads=28, gen_device="cuda", seed=7402)
    out_so2 = chunk_gated_delta_rule(**inp_so2, output_final_state=False, use_intracard_cp=False)
    plan_so2 = _single_cached_plan()
    assert plan_so2.meta_fn is not None
    assert plan_so2.inline_meta is False
    if sm == 78:
        assert routes[-1][0] == "k1k2_state_output"
    _assert_finite("output", out_so2)


@requires_sm90
def test_inline_meta_varlen_up_to_32_and_graph_replay(routes) -> None:
    scale = HEAD_SIZE**-0.5
    sm = _sm_count()

    def _single_cached_plan():
        assert len(sm90_prefill._LAUNCH_PLAN_CACHE) == 1
        return next(iter(sm90_prefill._LAUNCH_PLAN_CACHE.values()))

    def _to_cu(lengths: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        offs = [0]
        for length in lengths:
            offs.append(offs[-1] + length)
        return torch.tensor(offs, dtype=dtype, device="cuda")

    def _assert_meta_layout(plan, lengths: tuple[int, ...]) -> None:
        n = len(lengths)
        chunks = [(length + 63) // 64 for length in lengths]
        expected_offsets = [0]
        for nc in chunks:
            expected_offsets.append(expected_offsets[-1] + nc)
        expected_common = chunks[0] if len(set(chunks)) == 1 else 0
        expected_lpt = sorted(range(n), key=lambda idx: (-chunks[idx], idx))
        words = plan.seq_chunk_offsets[: 2 * n + 2].cpu().tolist()
        assert words[: n + 1] == expected_offsets
        assert words[n + 1] == expected_common
        assert words[n + 2 : 2 * n + 2] == expected_lpt

    # 1. N=10 MHA (varlen-n10, unequal lengths) & N=10 GVA3 (Hq=16, Hv=48, unequal lengths
    #    with active_tiles = 36 * 16 = 576 > 3 * sm to exercise dynamic k1_dedicated_counter).
    lengths_n10_mha = (257, 191, 130, 64, 129, 33, 95, 17, 128, 65)
    sm90_prefill.clear_workspace()
    inp_n10_mha = _make_inputs(lengths_n10_mha, q_heads=64, v_heads=64, initial_state=True, gen_device="cuda", seed=7501)
    out_n10_mha, st_n10_mha = chunk_gated_delta_rule(
        **inp_n10_mha, scale=scale, output_final_state=True, use_intracard_cp=False
    )
    plan_n10_mha = _single_cached_plan()
    assert plan_n10_mha.inline_meta is True
    assert plan_n10_mha.meta_fn is None
    assert plan_n10_mha.control_clear_words == 0
    assert routes[-1][0] != "intracard_cp"
    _assert_meta_layout(plan_n10_mha, lengths_n10_mha)
    ref_out, ref_st = _tokenwise_reference(**inp_n10_mha, scale=scale)
    _assert_output_close(out_n10_mha, ref_out)
    torch.testing.assert_close(st_n10_mha, ref_st, rtol=_STATE_RTOL, atol=_STATE_ATOL)
    out_n10_mha_only = chunk_gated_delta_rule(**inp_n10_mha, scale=scale, output_final_state=False, use_intracard_cp=False)
    assert torch.equal(out_n10_mha_only, out_n10_mha)

    lengths_n10_gva3 = (513, 321, 256, 193, 190, 129, 128, 97, 65, 33)
    sm90_prefill.clear_workspace()
    inp_n10_gva3 = _make_inputs(lengths_n10_gva3, q_heads=16, v_heads=48, initial_state=True, gen_device="cuda", seed=7502)
    out_n10_gva3, st_n10_gva3 = chunk_gated_delta_rule(
        **inp_n10_gva3, scale=scale, output_final_state=True, use_intracard_cp=False
    )
    plan_n10_gva3 = _single_cached_plan()
    assert plan_n10_gva3.inline_meta is True
    assert plan_n10_gva3.meta_fn is None
    assert plan_n10_gva3.control_clear_words == 0
    assert routes[-1][0] != "intracard_cp"
    assert plan_n10_gva3.total_chunks * 16 > sm * 3
    assert len(sm90_prefill._K1_COUNTER_CACHE) == 1
    assert plan_n10_gva3.k1_counter is next(iter(sm90_prefill._K1_COUNTER_CACHE.values()))
    assert int(plan_n10_gva3.k1_counter.item()) == 0
    _assert_meta_layout(plan_n10_gva3, lengths_n10_gva3)
    ref_out, ref_st = _tokenwise_reference(**inp_n10_gva3, scale=scale)
    _assert_output_close(out_n10_gva3, ref_out)
    torch.testing.assert_close(st_n10_gva3, ref_st, rtol=_STATE_RTOL, atol=_STATE_ATOL)
    # Re-run on the cached plan with negated inputs to confirm k1_dedicated_counter self-resets.
    inp_n10_gva3["v"].neg_()
    assert inp_n10_gva3["initial_state"] is not None
    inp_n10_gva3["initial_state"].neg_()
    out_n10_gva3_neg, st_n10_gva3_neg = chunk_gated_delta_rule(
        **inp_n10_gva3, scale=scale, output_final_state=True, use_intracard_cp=False
    )
    assert _single_cached_plan() is plan_n10_gva3
    assert int(plan_n10_gva3.k1_counter.item()) == 0
    _assert_output_close(out_n10_gva3_neg, -ref_out)
    torch.testing.assert_close(st_n10_gva3_neg, -ref_st, rtol=_STATE_RTOL, atol=_STATE_ATOL)

    # 2. N=20 MHA (varlen-n20, unequal lengths).
    lengths_n20 = (
        193,
        129,
        128,
        97,
        65,
        64,
        63,
        33,
        17,
        1,
        160,
        127,
        96,
        70,
        65,
        64,
        48,
        32,
        19,
        5,
    )
    sm90_prefill.clear_workspace()
    inp_n20 = _make_inputs(lengths_n20, q_heads=64, v_heads=64, initial_state=True, gen_device="cuda", seed=7503)
    out_n20, st_n20 = chunk_gated_delta_rule(**inp_n20, scale=scale, output_final_state=True, use_intracard_cp=False)
    plan_n20 = _single_cached_plan()
    assert plan_n20.inline_meta is True
    assert plan_n20.meta_fn is None
    assert plan_n20.control_clear_words == 0
    _assert_meta_layout(plan_n20, lengths_n20)
    ref_out, ref_st = _tokenwise_reference(**inp_n20, scale=scale)
    _assert_output_close(out_n20, ref_out)
    torch.testing.assert_close(st_n20, ref_st, rtol=_STATE_RTOL, atol=_STATE_ATOL)

    # 3. N=32 boundary (MAX_SEQUENCES): equal-length (common == 2) and unequal-length with
    #    chunk-count ties (common == 0), checking inline common and LPT32 rank parity.
    lengths_n32_eq = (65,) * MAX_SEQUENCES
    lengths_n32_ties = (
        17,
        130,
        65,
        1,
        64,
        129,
        33,
        131,
        128,
        63,
        132,
        19,
        66,
        32,
        95,
        192,
        65,
        129,
        17,
        64,
        130,
        48,
        63,
        127,
        70,
        1,
        131,
        33,
        66,
        128,
        19,
        133,
    )
    for idx, lengths_n32 in enumerate((lengths_n32_eq, lengths_n32_ties)):
        assert len(lengths_n32) == MAX_SEQUENCES
        sm90_prefill.clear_workspace()
        inp_n32 = _make_inputs(lengths_n32, q_heads=8, v_heads=8, initial_state=True, gen_device="cuda", seed=7510 + idx)
        out_n32, st_n32 = chunk_gated_delta_rule(**inp_n32, scale=scale, output_final_state=True, use_intracard_cp=False)
        plan_n32 = _single_cached_plan()
        assert plan_n32.inline_meta is True
        assert plan_n32.meta_fn is None
        assert plan_n32.control_clear_words == 0
        _assert_meta_layout(plan_n32, lengths_n32)
        ref_out, ref_st = _tokenwise_reference(**inp_n32, scale=scale)
        _assert_output_close(out_n32, ref_out)
        torch.testing.assert_close(st_n32, ref_st, rtol=_STATE_RTOL, atol=_STATE_ATOL)

    # 4. N=33 fallback (> MAX_SEQUENCES): must fall back to GDNChunkMetaKernel.
    lengths_n33 = tuple(17 + ((i * 29) % 80) for i in range(MAX_SEQUENCES + 1))
    sm90_prefill.clear_workspace()
    inp_n33 = _make_inputs(lengths_n33, q_heads=8, v_heads=8, initial_state=True, gen_device="cuda", seed=7520)
    out_n33, st_n33 = chunk_gated_delta_rule(**inp_n33, scale=scale, output_final_state=True, use_intracard_cp=False)
    plan_n33 = _single_cached_plan()
    assert plan_n33.inline_meta is False
    assert plan_n33.meta_fn is not None
    ref_out, ref_st = _tokenwise_reference(**inp_n33, scale=scale)
    _assert_output_close(out_n33, ref_out)
    torch.testing.assert_close(st_n33, ref_st, rtol=_STATE_RTOL, atol=_STATE_ATOL)

    # 5. CUDA Graph capture + in-place cu_seqlens mutation replay (N=4, int32 & int64),
    #    crossing equal <-> unequal splits that change both actual_chunks and common.
    n4_splits = (
        (384, 384, 384, 384),  # chunks=(6, 6, 6, 6), actual=24, common=6
        (641, 193, 577, 125),  # chunks=(11, 4, 10, 2), actual=27, common=0
        (385, 512, 385, 254),  # chunks=(7, 8, 7, 4), actual=26, common=0 (tie 0 vs 2)
        (384, 384, 384, 384),  # back to equal: actual=24, common=6
    )
    for idx, cu_dtype in enumerate((torch.int32, torch.int64)):
        inp_n4 = _make_inputs(
            n4_splits[0],
            q_heads=64,
            v_heads=64,
            initial_state=True,
            cu_dtype=cu_dtype,
            gen_device="cuda",
            seed=7530 + idx,
        )
        graph, result = _capture_prefill(inp_n4, final=True)
        if sm == 78:
            assert routes[-1][0] == "k1k2_staggered"
        for step, split_lens in enumerate(n4_splits):
            inp_n4["cu_seqlens"].copy_(_to_cu(split_lens, cu_dtype))
            expected = chunk_gated_delta_rule(**inp_n4, output_final_state=True, use_intracard_cp=False)
            if step == 0:
                plan_n4 = _single_cached_plan()
                assert plan_n4.inline_meta is True
                assert plan_n4.meta_fn is None
                assert plan_n4.control_clear_words == 0
            _assert_meta_layout(plan_n4, split_lens)
            assert torch.equal(
                chunk_gated_delta_rule(**inp_n4, output_final_state=False, use_intracard_cp=False),
                expected[0],
            )
            _check_replay(graph, result, expected)
            if step in (0, 1):
                ref_out, ref_st = _tokenwise_reference(**inp_n4, scale=scale)
                _assert_output_close(expected[0], ref_out)
                torch.testing.assert_close(expected[1], ref_st, rtol=_STATE_RTOL, atol=_STATE_ATOL)
        plans = list(sm90_prefill._LAUNCH_PLAN_CACHE.values())
        assert len(plans) == 2
        assert all(plan.meta_fn is None and plan.inline_meta is True and plan.control_clear_words == 0 for plan in plans)


def test_stagger_plan_tail_wave_and_qwen_1k() -> None:
    plan = sm90_prefill._stagger_plan
    assert plan(1, 48, 1024, 78, 2, 16) == (4, 5)
    assert plan(1, 48, 4096, 78, 2) == (4, 5)
    assert plan(1, 64, 1024, 78, 2, 32) is None
    assert plan(1, 64, 16384, 78, 2) == (3, 5)
    assert plan(2, 64, 1024, 78) is None
    assert plan(2, 48, 8192, 78) == (4, 5)
    assert plan(10, 64, 4096, 78) == (3, 4)
    assert plan(10, 64, 8192, 78) == (4, 5)
    assert plan(10, 64, 16384, 78) == (4, 5)
    assert plan(20, 64, 16384, 78) == (2, 3)
    assert plan(20, 64, 7680, 78) == (2, 3)
    assert plan(10, 48, 8192, 78) == (4, 5)
    assert plan(10, 48, 5120, 78) == (4, 5)
    assert plan(1, 78, 4096, 78) is None
    assert plan(2, 78, 8192, 78) is None


@requires_sm90
def test_tail_wave_staggered_graph_replay_and_zero_memset(routes) -> None:
    scale = HEAD_SIZE**-0.5
    sm = _sm_count()

    # N=10, Hv=64, T=4096 (jobs=640, prefix=546, tail=94 on SM=78):
    # uniform (7 chunks/seq -> sliced=True) -> skewed (32 & 4 chunks -> sliced=False LPT32) -> uniform.
    uniform_lens = (410,) * 6 + (409,) * 4
    skewed_lens = (2048,) + (228,) * 5 + (227,) * 4
    assert sum(uniform_lens) == 4096 and sum(skewed_lens) == 4096

    def _to_cu(lengths: tuple[int, ...]) -> torch.Tensor:
        offs = [0]
        for length in lengths:
            offs.append(offs[-1] + length)
        return torch.tensor(offs, dtype=torch.int64, device="cuda")

    uniform_cu = _to_cu(uniform_lens)
    skewed_cu = _to_cu(skewed_lens)

    for has_init in (False, True):
        inp = _make_inputs(
            uniform_lens,
            q_heads=64,
            v_heads=64,
            initial_state=has_init,
            gen_device="cuda",
            seed=5100 + int(has_init),
        )
        graph, result = _capture_prefill(inp, final=True)
        if sm == 78:
            assert routes[-1][0] == "k1k2_staggered"

        for step, cu in enumerate((uniform_cu, skewed_cu, uniform_cu)):
            inp["cu_seqlens"].copy_(cu)
            expected = chunk_gated_delta_rule(**inp, output_final_state=True, use_intracard_cp=False)
            out_only = chunk_gated_delta_rule(**inp, output_final_state=False, use_intracard_cp=False)
            assert torch.equal(out_only, expected[0])
            _check_replay(graph, result, expected)

            if step in (0, 1):
                ref_out, ref_state = _tokenwise_reference(**inp, scale=scale)
                _assert_output_close(expected[0], ref_out)
                torch.testing.assert_close(expected[1], ref_state, rtol=_STATE_RTOL, atol=_STATE_ATOL)
            if step == 0:
                plans = [
                    plan
                    for key, plan in sm90_prefill._LAUNCH_PLAN_CACHE.items()
                    if key[2] == 4096 and key[3] == 10 and key[5] == 64 and key[8] == has_init
                ]
                assert len(plans) >= 2
                assert all(plan.control_clear_words == 0 for plan in plans)
                if sm == 78:
                    assert all(plan.route == sm90_prefill._ROUTE_STAGGERED for plan in plans)

        if not has_init:
            inp["cu_seqlens"].copy_(uniform_cu)
            graph_no_final, result_no_final = _capture_prefill(inp, final=False)
            if sm == 78:
                assert routes[-1][0] == "k1k2_staggered"
            for cu in (uniform_cu, skewed_cu, uniform_cu):
                inp["cu_seqlens"].copy_(cu)
                expected_only = chunk_gated_delta_rule(**inp, output_final_state=False, use_intracard_cp=False)
                _check_replay(graph_no_final, result_no_final, expected_only)

    # Multi-wave tail-staggered parity: N=20 Hv=64 T=7680 (D=2), N=10 Hq=16 Hv=48 T=5120 (D=4),
    # and qwen-1k V64 staggered N=1 Hq=16 Hv=48 T=1024 (D=4).
    parity_cases = [
        ((384,) * 20, 64, 64, False, 5201),
        ((512,) * 10, 16, 48, True, 5202),
        ((1024,), 16, 48, True, 5203),
    ]
    for lengths, hq, hv, has_init, seed in parity_cases:
        inp = _make_inputs(lengths, q_heads=hq, v_heads=hv, initial_state=has_init, gen_device="cuda", seed=seed)
        out, state = chunk_gated_delta_rule(**inp, output_final_state=True, use_intracard_cp=False)
        out_only = chunk_gated_delta_rule(**inp, output_final_state=False, use_intracard_cp=False)
        if sm == 78:
            assert routes[-2:] == [("k1k2_staggered", 1)] * 2
        if len(lengths) > 1:
            plans = [
                plan
                for key, plan in sm90_prefill._LAUNCH_PLAN_CACHE.items()
                if key[2] == sum(lengths) and key[3] == len(lengths) and key[5] == hv
            ]
            assert plans and all(plan.control_clear_words == 0 for plan in plans)
        assert torch.equal(out_only, out)
        ref_out, ref_state = _tokenwise_reference(**inp, scale=scale)
        _assert_output_close(out, ref_out)
        torch.testing.assert_close(state, ref_state, rtol=_STATE_RTOL, atol=_STATE_ATOL)


@requires_sm90
def test_state_output_owner_boundary_and_replay(routes):
    # Packed V128 has one owner per (sequence, value head). 512 ends
    # precisely on the eight-chunk publication, 513 adds a ragged ninth.
    inp = _make_inputs((512, 512), q_heads=28, v_heads=28, gen_device="cuda")
    graph, result = _capture_prefill(inp, final=False)
    if _sm_count() == 78:
        assert routes[-1][0] == "k1k2_state_output"
    for split in (512, 513, 448, 512):
        inp["cu_seqlens"][1:2].fill_(split)
        expected = chunk_gated_delta_rule(**inp, use_intracard_cp=False)
        _check_replay(graph, result, expected)
        if split == 513:
            ref, _ = _tokenwise_reference(**inp, scale=HEAD_SIZE**-0.5)
            _assert_output_close(result, ref)

    inp = _make_inputs((341, 342, 341), q_heads=19, v_heads=19, initial_state=True, gen_device="cuda")
    out, state = chunk_gated_delta_rule(**inp, output_final_state=True, use_intracard_cp=False)
    if _sm_count() == 78:
        assert routes[-1][0] == "k1k2k3_split"
    ref, ref_state = _tokenwise_reference(**inp, scale=HEAD_SIZE**-0.5)
    _assert_output_close(out, ref)
    torch.testing.assert_close(state, ref_state, rtol=_STATE_RTOL, atol=_STATE_ATOL)


@requires_sm90
@pytest.mark.parametrize("tiles", [5, 6, 7, 11, 12, 13])
def test_output_p2_stage_wrap(tiles):
    # Force a single persistent CTA, so all valid tiles wrap the same HUG
    # (3) and A/Q/O (2) rings. One invalid slot follows the partial tile.
    gen = torch.Generator(device="cuda").manual_seed(3100 + tiles)
    chunks = tiles + 1
    tokens = (tiles - 1) * 64 + 37
    scale = HEAD_SIZE**-0.5

    def values(*shape):
        return (torch.randn(shape, generator=gen, device="cuda") * 0.1).bfloat16()

    q = values(tokens, 1, HEAD_SIZE)
    h = values(chunks, 1, VALUE_SIZE, HEAD_SIZE)
    a = values(chunks, 1, 64, 64)
    u = values(chunks, 1, 64, VALUE_SIZE)
    gf = torch.rand((chunks, 1, 2, 64), generator=gen, device="cuda")
    starts = torch.arange(chunks, dtype=torch.int32, device="cuda") * 64
    valid = (tokens - starts).clamp(0, 64)
    storage = torch.full((chunks * 64, 1, VALUE_SIZE), float("nan"), device="cuda", dtype=q.dtype)
    out = storage[:tokens]
    stream = sm90_prefill._cu_stream_cached(torch.cuda.current_stream().cuda_stream)
    args = (starts, valid, out, tokens, chunks, 1, 1, 1, scale)
    # K3 ignores W. Supply a shape-compatible placeholder without another allocation.
    fn = sm90_prefill._compile_k3_output(
        q, h, (a, u, u, gf), *args, single_sequence=False, strided_inputs=False, stream=stream
    )
    fn(q, h, a, u, gf, *args, stream)

    q_tiles = torch.nn.functional.pad(q[:, 0].float(), (0, 0, 0, tiles * 64 - tokens)).view(tiles, 64, HEAD_SIZE)
    ref = q_tiles @ h[:tiles, 0].float().transpose(1, 2)
    ref *= gf[:tiles, 0, 0, :, None] * scale
    ref += a[:tiles, 0].float() @ u[:tiles, 0].float()
    _assert_output_close(out[:, 0], ref.reshape(-1, VALUE_SIZE)[:tokens])
    assert torch.isnan(storage[tokens:]).all()


def _packed_lengths(n: int, distribution: str) -> tuple[int, ...]:
    # Keep the FP64 oracle small while exceeding 512 head-chunk tiles even
    # after skipping the empty slots at the end of the packed workspace.
    total = 769
    if distribution == "random":
        cuts = sorted(random.Random(900 + n).sample(range(1, total), n - 1))
        return tuple(b - a for a, b in pairwise([0, *cuts, total]))
    prefix = (total // 2,) if distribution == "skewed" else ()
    count = n - len(prefix)
    base, extra = divmod(total - sum(prefix), count)
    return prefix + tuple(base + (i < extra) for i in range(count))


@requires_sm90
@pytest.mark.parametrize("n", [10, 20])
@pytest.mark.parametrize("distribution", ["uniform", "random", "skewed"])
def test_mha_packed_streaming_and_tail(n, distribution):
    lengths = _packed_lengths(n, distribution)
    chunks = sum((length + 63) // 64 for length in lengths)
    assert chunks < sm90_prefill._max_packed_chunks(sum(lengths), n)
    assert chunks * 64 >= 512 and any(length % 64 for length in lengths)
    inp = _make_inputs(lengths, q_heads=64, v_heads=64, gen_device="cuda")
    out = chunk_gated_delta_rule(**inp)
    ref, _ = _tokenwise_reference(**inp, scale=HEAD_SIZE**-0.5)
    _assert_output_close(out, ref)


@requires_sm90
@pytest.mark.parametrize("has_g,has_beta", [(False, True), (True, False), (False, False)])
def test_mha_single_streaming_optional_gates(has_g, has_beta):
    # 9 x 64 tiles exercise several trips around the 234-CTA grid. Bound
    # the decay-free recurrence without requesting in-kernel normalization.
    inp = _make_inputs((513,), q_heads=64, v_heads=64, has_g=has_g, has_beta=has_beta, gen_device="cuda")
    for name in ("q", "k"):
        inp[name] = torch.nn.functional.normalize(inp[name].float(), dim=-1).bfloat16()
    out, state = chunk_gated_delta_rule(**inp, output_final_state=True)
    ref, ref_state = _tokenwise_reference(**inp, scale=HEAD_SIZE**-0.5)
    _assert_output_close(out, ref)
    torch.testing.assert_close(state, ref_state, rtol=_STATE_RTOL, atol=_STATE_ATOL)


@requires_sm90
@pytest.mark.parametrize(
    "hq,tokens,parts,split0_direct",
    [
        (2, 4096, 4, False),
        (2, 8192, 7, True),
        (2, 16384, 7, True),
        (4, 8192, 3, False),
        (4, 16384, 3, False),
    ],
)
def test_cp_auto_plan_cache(hq, tokens, parts, split0_direct):
    sm = _sm_count()
    kwargs = dict(total_tokens=tokens, num_sequences=1, num_q_heads=hq, num_v_heads=3 * hq, sm_count=sm, mode=CPMode.AUTO)
    plan = cp_driver.plan_intracard_cp(**kwargs, is_capturing=False)
    if sm == 78:
        assert plan is not None and plan.num_partitions == parts and plan.split0_direct is split0_direct
        if split0_direct:
            tail = [b - a for a, b in pairwise(plan.seg_chunks[1:])]
            assert plan.seg_chunks[1] > tail[0]
            if (hq, tokens) == (2, 16384):
                assert plan.seg_chunks[1] == 40 and tail == [36] * 6
    if plan is not None:
        assert plan.bounds[0] == 0 and plan.bounds[-1] == tokens
        assert all(a < b for a, b in pairwise(plan.bounds))
        assert cp_driver.plan_intracard_cp(**kwargs, is_capturing=False) is plan
    assert cp_driver.plan_intracard_cp(**kwargs, is_capturing=True) is None
    cp_driver.clear_cp_caches()
    rebuilt = cp_driver.plan_intracard_cp(**kwargs, is_capturing=False)
    assert rebuilt == plan
    if plan is not None:
        assert rebuilt is not plan


@requires_sm90
def test_cp_mixed_pass_cache_reuse(routes):
    cp_driver.clear_cp_caches()
    inp = _make_inputs((16384,), q_heads=2, v_heads=6, initial_state=True, gen_device="cuda")
    for _ in range(2):
        ref, ref_state = chunk_gated_delta_rule(**inp, output_final_state=True, use_intracard_cp=False)
        out, state = chunk_gated_delta_rule(**inp, output_final_state=True, use_intracard_cp=CPMode.AUTO)
        if _sm_count() == 78:
            assert routes[-1] == ("intracard_cp", 7)
            # The CP bundle key records use_v64 for Pass 1A, Pass 1B, Pass 2 and split0_direct.
            (key,) = cp_driver._KERNEL_CACHE
            assert key[5:9] == (False, False, True, True)
        _assert_output_close(out, ref)
        torch.testing.assert_close(state, ref_state, rtol=_STATE_RTOL, atol=_STATE_ATOL)
        inp["v"] = -inp["v"]
    cp_driver.clear_cp_caches()
    assert not cp_driver._KERNEL_CACHE and not cp_driver._META_CACHE and not cp_driver._SCRATCH_CACHE


@requires_sm90
@pytest.mark.parametrize("tokens", [101, 1025])
def test_cp_force_graph(routes, tokens):
    # Two chunks omit Pass 1B. A longer input also exercises the serial
    # transition pass on capture when the eager plan uses the auxiliary stream.
    inp = _make_inputs((tokens,), q_heads=4, v_heads=12, initial_state=True, gen_device="cuda")
    ref, ref_state = chunk_gated_delta_rule(**inp, output_final_state=True, use_intracard_cp=False)
    eager = chunk_gated_delta_rule(**inp, output_final_state=True, use_intracard_cp=CPMode.FORCE)
    eager_route = routes[-1]
    assert eager_route[0] == "intracard_cp"
    if tokens == 101:
        assert eager_route[1] == 2
    elif _sm_count() == 78:
        assert eager_route[1] == 3
    _assert_output_close(eager[0], ref)
    torch.testing.assert_close(eager[1], ref_state, rtol=_STATE_RTOL, atol=_STATE_ATOL)
    graph, result = _capture_prefill(inp, mode=CPMode.FORCE)
    assert routes[-1] == eager_route
    _check_replay(graph, result, eager)
    inp["v"].neg_()
    changed = chunk_gated_delta_rule(**inp, output_final_state=True, use_intracard_cp=CPMode.FORCE)
    _check_replay(graph, result, changed)


@requires_sm90
@pytest.mark.parametrize("has_init", [False, True])
def test_cp_split0_direct_ragged_and_indices(routes, has_init):
    # 8205 = 128*64 + 13 chunks triggers split0_direct with a ragged last chunk.
    inp = _make_inputs((8205,), q_heads=2, v_heads=6, initial_state=has_init, gen_device="cuda", seed=4100 + int(has_init))
    ref, ref_state = chunk_gated_delta_rule(**inp, output_final_state=True, use_intracard_cp=False)
    out, state = chunk_gated_delta_rule(**inp, output_final_state=True, use_intracard_cp=CPMode.AUTO)
    if _sm_count() == 78:
        assert routes[-1] == ("intracard_cp", 7)
    _assert_output_close(out, ref)
    torch.testing.assert_close(state, ref_state, rtol=_STATE_RTOL, atol=_STATE_ATOL)

    # Also verify output_final_state=False and indexed state slots (including -1 sentinel).
    out_only = chunk_gated_delta_rule(**inp, output_final_state=False, use_intracard_cp=CPMode.AUTO)
    _assert_output_close(out_only, ref)

    if has_init:
        pool = torch.zeros((3, 6, VALUE_SIZE, HEAD_SIZE), dtype=torch.float32, device="cuda")
        pool[2].copy_(inp["initial_state"][0])
        init_idx = torch.tensor([2], dtype=torch.int32, device="cuda")
        final_pool = torch.full((3, 6, VALUE_SIZE, HEAD_SIZE), -7.0, dtype=torch.float32, device="cuda")
        final_idx = torch.tensor([1], dtype=torch.int32, device="cuda")
        out_idx, _ = chunk_gated_delta_rule(
            inp["q"],
            inp["k"],
            inp["v"],
            g=inp["g"],
            beta=inp["beta"],
            initial_state=pool,
            initial_state_indices=init_idx,
            output_final_state=True,
            output_state=final_pool,
            final_state_indices=final_idx,
            cu_seqlens=inp["cu_seqlens"],
            use_intracard_cp=CPMode.AUTO,
        )
        _assert_output_close(out_idx, ref)
        torch.testing.assert_close(final_pool[1], ref_state[0], rtol=_STATE_RTOL, atol=_STATE_ATOL)
        assert bool((final_pool[0] == -7.0).all()) and bool((final_pool[2] == -7.0).all())

        # Sentinel -1 skips initial state read (zero init) and skips final state write.
        ref_zero = chunk_gated_delta_rule(
            inp["q"],
            inp["k"],
            inp["v"],
            g=inp["g"],
            beta=inp["beta"],
            cu_seqlens=inp["cu_seqlens"],
            use_intracard_cp=False,
        )
        init_idx.fill_(-1)
        final_idx.fill_(-1)
        final_pool.fill_(-9.0)
        out_sent, _ = chunk_gated_delta_rule(
            inp["q"],
            inp["k"],
            inp["v"],
            g=inp["g"],
            beta=inp["beta"],
            initial_state=pool,
            initial_state_indices=init_idx,
            output_final_state=True,
            output_state=final_pool,
            final_state_indices=final_idx,
            cu_seqlens=inp["cu_seqlens"],
            use_intracard_cp=CPMode.AUTO,
        )
        _assert_output_close(out_sent, ref_zero)
        assert bool((final_pool == -9.0).all())

        # CUDA Graph capture & replay collapses all 3 Pass 1 grids onto main_s.
        graph, result = _capture_prefill(inp, mode=CPMode.FORCE)
        if _sm_count() == 78:
            assert routes[-1] == ("intracard_cp", 7)
        _check_replay(graph, result, (out, state))


@requires_sm90
@pytest.mark.parametrize(
    "q_heads,v_heads,has_init,output_final_state,expected_parts",
    [
        (4, 12, False, False, 3),
        (4, 12, True, True, 3),
        (2, 6, False, False, 7),
        (2, 6, True, True, 7),
    ],
)
def test_cp_tf32_scan_parity(
    routes, q_heads: int, v_heads: int, has_init: bool, output_final_state: bool, expected_parts: int
) -> None:
    inp = _make_inputs(
        (8192,),
        q_heads=q_heads,
        v_heads=v_heads,
        initial_state=has_init,
        gen_device="cuda",
        seed=4200 + v_heads + int(has_init),
    )
    scale = HEAD_SIZE**-0.5
    ref_out, ref_state = _tokenwise_reference(**inp, scale=scale)
    res = chunk_gated_delta_rule(
        **inp,
        scale=scale,
        output_final_state=output_final_state,
        use_intracard_cp=CPMode.AUTO,
    )
    if _sm_count() == 78:
        assert routes[-1] == ("intracard_cp", expected_parts)
    if output_final_state:
        assert isinstance(res, tuple) and len(res) == 2
        out, state = res
        _assert_finite("final_state", state)
        torch.testing.assert_close(state, ref_state, rtol=_STATE_RTOL, atol=_STATE_ATOL)
    else:
        assert isinstance(res, torch.Tensor)
        out = res
    _assert_finite("output", out)
    _assert_output_close(out, ref_out)


@requires_sm90
def test_cp_p3_inline_ozaki_scan_edge_cases(routes) -> None:
    scale = HEAD_SIZE**-0.5
    sm = _sm_count()

    # 1. tokens=192 (P=3, seg_chunks=(0, 1, 2, 3) -> seq==2 has seq_chunks == 1).
    plan_192 = cp_driver.plan_intracard_cp(
        total_tokens=192,
        num_sequences=1,
        num_q_heads=4,
        num_v_heads=12,
        sm_count=sm,
        mode=CPMode.FORCE,
        is_capturing=False,
    )
    if sm == 78:
        assert plan_192 is not None and plan_192.num_partitions == 3 and plan_192.seg_chunks == (0, 1, 2, 3)

    for has_init in (False, True):
        inp_192 = _make_inputs(
            (192,),
            q_heads=4,
            v_heads=12,
            initial_state=has_init,
            gen_device="cuda",
            seed=4300 + int(has_init),
        )
        ref_out, ref_state = _tokenwise_reference(**inp_192, scale=scale)
        for output_final_state in (False, True):
            res = chunk_gated_delta_rule(
                **inp_192,
                scale=scale,
                output_final_state=output_final_state,
                use_intracard_cp=CPMode.FORCE,
            )
            if sm == 78:
                assert routes[-1] == ("intracard_cp", 3)
            if output_final_state:
                assert isinstance(res, tuple) and len(res) == 2
                out, state = res
                _assert_finite("final_state", state)
                torch.testing.assert_close(state, ref_state, rtol=_STATE_RTOL, atol=_STATE_ATOL)
            else:
                assert isinstance(res, torch.Tensor)
                out = res
            _assert_finite("output", out)
            _assert_output_close(out, ref_out)

    # 2. tokens=16384, Hq=4, Hv=12 (tp4-16k rebalanced (86, 86, 84) plan with inline scan).
    plan_16k = cp_driver.plan_intracard_cp(
        total_tokens=16384,
        num_sequences=1,
        num_q_heads=4,
        num_v_heads=12,
        sm_count=sm,
        mode=CPMode.AUTO,
        is_capturing=False,
    )
    if sm == 78:
        assert plan_16k is not None and plan_16k.num_partitions == 3 and plan_16k.seg_chunks == (0, 86, 172, 256)

    for has_init, output_final_state in ((False, False), (True, True)):
        inp_16k = _make_inputs(
            (16384,),
            q_heads=4,
            v_heads=12,
            initial_state=has_init,
            gen_device="cuda",
            seed=4400 + int(has_init),
        )
        ref = chunk_gated_delta_rule(
            **inp_16k,
            scale=scale,
            output_final_state=output_final_state,
            use_intracard_cp=False,
        )
        sm90_prefill.clear_workspace()
        got = chunk_gated_delta_rule(
            **inp_16k,
            scale=scale,
            output_final_state=output_final_state,
            use_intracard_cp=CPMode.AUTO,
        )
        if sm == 78:
            assert routes[-1] == ("intracard_cp", 3)
            assert len(cp_driver._KERNEL_CACHE) == 1
            (bundle,) = cp_driver._KERNEL_CACHE.values()
            assert len(bundle) == 3
            _, scan_fn, _ = bundle
            assert scan_fn is None
        if output_final_state:
            assert isinstance(got, tuple) and len(got) == 2
            assert isinstance(ref, tuple) and len(ref) == 2
            out, state = got
            ref_out, ref_state = ref
            _assert_finite("final_state", state)
            torch.testing.assert_close(state, ref_state, rtol=_STATE_RTOL, atol=_STATE_ATOL)
        else:
            assert isinstance(got, torch.Tensor)
            assert isinstance(ref, torch.Tensor)
            out, ref_out = got, ref
        _assert_finite("output", out)
        _assert_output_close(out, ref_out)


@requires_sm90
def test_fold_scale_mixed_scales_and_cache_reuse() -> None:
    scales = (HEAD_SIZE**-0.5, 0.25, -0.1, 0.0, 1e-6, 1e5)
    default_scale = HEAD_SIZE**-0.5

    def _check_scaled_output(got: torch.Tensor, ref: torch.Tensor, scale: float) -> None:
        if scale == 0.0:
            assert bool((got == 0).all()), f"scale=0.0 must produce exact zeros, max={float(got.abs().max())}"
            return
        _assert_finite("output", got)
        if 1e-4 <= abs(scale) <= 1.0:
            _assert_output_close(got, ref)
        else:
            norm = default_scale / abs(scale)
            _assert_output_close(got.float() * norm, ref.float() * norm)

    # Verify _should_fold_scale boundary policy directly.
    assert sm90_prefill._should_fold_scale(default_scale) is True
    assert sm90_prefill._should_fold_scale(0.0884) is True
    assert sm90_prefill._should_fold_scale(0.25) is True
    assert sm90_prefill._should_fold_scale(-0.1) is True
    assert sm90_prefill._should_fold_scale(0.0) is False
    assert sm90_prefill._should_fold_scale(1e-6) is False
    assert sm90_prefill._should_fold_scale(1e5) is False
    assert sm90_prefill._should_fold_scale(float("inf")) is False
    assert sm90_prefill._should_fold_scale(float("nan")) is False

    # 1. MHA (Hq=64, Hv=64, T=512), both has_g=True and has_g=False, plus plan-cache reuse check.
    for has_g in (True, False):
        inp = _make_inputs((512,), q_heads=64, v_heads=64, has_g=has_g, gen_device="cuda", seed=6100 + int(has_g))
        if not has_g:
            for name in ("q", "k"):
                inp[name] = torch.nn.functional.normalize(inp[name].float(), dim=-1).bfloat16()

        sm90_prefill.clear_workspace()
        out_0884 = chunk_gated_delta_rule(**inp, scale=0.0884, use_intracard_cp=CPMode.OFF)
        ref_0884, _ = _tokenwise_reference(**inp, scale=0.0884)
        _check_scaled_output(out_0884, ref_0884, 0.0884)

        assert len(sm90_prefill._LAUNCH_PLAN_CACHE) == 1
        plan_key, plan_obj = next(iter(sm90_prefill._LAUNCH_PLAN_CACHE.items()))
        assert plan_obj.fold_scale is True
        compiled_before = len(_compiled)

        out_025 = chunk_gated_delta_rule(**inp, scale=0.25, use_intracard_cp=CPMode.OFF)
        ref_025, _ = _tokenwise_reference(**inp, scale=0.25)
        _check_scaled_output(out_025, ref_025, 0.25)
        assert len(sm90_prefill._LAUNCH_PLAN_CACHE) == 1
        assert sm90_prefill._LAUNCH_PLAN_CACHE[plan_key] is plan_obj
        assert len(_compiled) == compiled_before

        for scale in scales:
            if scale == 0.25:
                continue
            out = chunk_gated_delta_rule(**inp, scale=scale, use_intracard_cp=CPMode.OFF)
            ref_out, _ = _tokenwise_reference(**inp, scale=scale)
            _check_scaled_output(out, ref_out, scale)
        assert len(sm90_prefill._LAUNCH_PLAN_CACHE) == 2

    # 2. GVA3 staggered (Hq=16, Hv=48, T=1024, output_final_state=True).
    inp_gva = _make_inputs((1024,), q_heads=16, v_heads=48, initial_state=True, gen_device="cuda", seed=6200)
    sm90_prefill.clear_workspace()
    out_gva_0884, st_gva_0884 = chunk_gated_delta_rule(
        **inp_gva, scale=0.0884, output_final_state=True, use_intracard_cp=CPMode.OFF
    )
    ref_gva_0884, ref_st_gva = _tokenwise_reference(**inp_gva, scale=0.0884)
    _check_scaled_output(out_gva_0884, ref_gva_0884, 0.0884)
    torch.testing.assert_close(st_gva_0884, ref_st_gva, rtol=_STATE_RTOL, atol=_STATE_ATOL)

    assert len(sm90_prefill._LAUNCH_PLAN_CACHE) == 1
    gva_key, gva_plan = next(iter(sm90_prefill._LAUNCH_PLAN_CACHE.items()))
    assert gva_plan.fold_scale is True
    compiled_before = len(_compiled)

    out_gva_025, st_gva_025 = chunk_gated_delta_rule(
        **inp_gva, scale=0.25, output_final_state=True, use_intracard_cp=CPMode.OFF
    )
    ref_gva_025, _ = _tokenwise_reference(**inp_gva, scale=0.25)
    _check_scaled_output(out_gva_025, ref_gva_025, 0.25)
    torch.testing.assert_close(st_gva_025, ref_st_gva, rtol=_STATE_RTOL, atol=_STATE_ATOL)
    assert len(sm90_prefill._LAUNCH_PLAN_CACHE) == 1
    assert sm90_prefill._LAUNCH_PLAN_CACHE[gva_key] is gva_plan
    assert len(_compiled) == compiled_before

    for scale in scales:
        if scale == 0.25:
            continue
        out, st = chunk_gated_delta_rule(**inp_gva, scale=scale, output_final_state=True, use_intracard_cp=CPMode.OFF)
        ref_out, ref_st = _tokenwise_reference(**inp_gva, scale=scale)
        _check_scaled_output(out, ref_out, scale)
        _assert_finite("final_state", st)
        torch.testing.assert_close(st, ref_st, rtol=_STATE_RTOL, atol=_STATE_ATOL)

    # 3. CP (Hq=2, Hv=6, T=8192, scale=0.25 and scale=0.0, output_final_state=True).
    inp_cp = _make_inputs((8192,), q_heads=2, v_heads=6, initial_state=True, gen_device="cuda", seed=6300)
    sm90_prefill.clear_workspace()
    out_cp_0884, st_cp_0884 = chunk_gated_delta_rule(
        **inp_cp, scale=0.0884, output_final_state=True, use_intracard_cp=CPMode.AUTO
    )
    ref_cp_0884, ref_st_cp = _tokenwise_reference(**inp_cp, scale=0.0884)
    _check_scaled_output(out_cp_0884, ref_cp_0884, 0.0884)
    torch.testing.assert_close(st_cp_0884, ref_st_cp, rtol=_STATE_RTOL, atol=_STATE_ATOL)

    assert len(sm90_prefill._LAUNCH_PLAN_CACHE) == 1
    cp_key, cp_plan = next(iter(sm90_prefill._LAUNCH_PLAN_CACHE.items()))
    assert cp_plan.fold_scale is True
    compiled_before = len(_compiled)

    for scale in (0.25, 0.0):
        out_cp, st_cp = chunk_gated_delta_rule(**inp_cp, scale=scale, output_final_state=True, use_intracard_cp=CPMode.AUTO)
        ref_cp, ref_st = _tokenwise_reference(**inp_cp, scale=scale)
        _check_scaled_output(out_cp, ref_cp, scale)
        _assert_finite("final_state", st_cp)
        torch.testing.assert_close(st_cp, ref_st, rtol=_STATE_RTOL, atol=_STATE_ATOL)
        if scale == 0.25:
            assert len(sm90_prefill._LAUNCH_PLAN_CACHE) == 1
            assert sm90_prefill._LAUNCH_PLAN_CACHE[cp_key] is cp_plan
            assert len(_compiled) == compiled_before
