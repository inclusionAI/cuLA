# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""SM80 KDA prefill tests against a self-contained pure-torch token recurrence.

Forward-only: compares ``o`` (bf16, [B, T, H, V]) and ``ht`` (fp32, cuLA
VK layout [N, H, V, K]).  SM80/sm90 cuLA prefill keeps its state VK-transposed
(``state[v, k]``), so the reference builds the state in that same layout:
    d      = exp(lower_bound * sigmoid(exp(A_log) * (g + dt_bias)))
    H      = diag(d) @ H
    v_new  = sigmoid(beta) * (v - H^T @ k_norm)
    H      = H + v_new @ k_norm^T
    o      = H^T @ (q_norm * scale)
"""

from __future__ import annotations

import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from cula.kda import kda_prefill
from cula.ops.kda.sm80.fwd import CHUNK as _KDA_CHUNK
from cula.ops.kda.sm80.fwd import D as _KDA_D
from cula.ops.kda.sm80.fwd import _check_workspace_extents

pytestmark = [
    pytest.mark.kda_fast,
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 8,
        reason="SM80-family CUDA device required",
    ),
]

D = 128


# ---------------------------------------------------------------------------
# Pure-torch reference (chunk-free, token loop, fp32 accumulate)
# ---------------------------------------------------------------------------
def torch_kda_prefill_ref(
    q,  # (B, T, H, D) bf16
    k,  # (B, T, H, D) bf16
    v,  # (B, T, H, D) bf16
    g,  # (B, T, H, D) bf16, log-space gate input
    beta,  # (B, T, H) bf16, pre-sigmoid logits
    A_log,  # (H,) fp32
    dt_bias,  # (H, D) fp32
    initial_state=None,  # (N, H, V, K) fp32 (VK layout)
    scale=None,
    lower_bound=-5.0,
    cu_seqlens=None,  # (N+1,) int32
):
    """Returns (o: (B, T, H, V) fp32, ht: (N, H, V, K) fp32)."""
    B, T, H, head_dim = q.shape
    if scale is None:
        scale = head_dim**-0.5
    A = torch.exp(A_log.float())  # (H,)
    if cu_seqlens is None:
        seqs = [(b, 0, T) for b in range(B)]
        n_seqs = B
    else:
        cu = cu_seqlens.tolist()
        seqs = [(0, cu[i], cu[i + 1]) for i in range(len(cu) - 1)]
        n_seqs = len(seqs)

    if initial_state is None:
        ht = torch.zeros(n_seqs, H, head_dim, head_dim, dtype=torch.float32, device=q.device)
    else:
        ht = initial_state.float().clone()
    o = torch.zeros(B, T, H, head_dim, dtype=torch.float32, device=q.device)

    for n, (b, start, end) in enumerate(seqs):
        for t in range(start, end):
            for h in range(H):
                qv = q[b, t, h].float()
                kv = k[b, t, h].float()
                qn = qv * torch.rsqrt((qv * qv).sum() + 1e-6) * scale
                kn = kv * torch.rsqrt((kv * kv).sum() + 1e-6)

                x = A[h] * (g[b, t, h].float() + dt_bias[h].float())
                decay = torch.exp(lower_bound * torch.sigmoid(x))

                # Decay state, then delta-rule update (VK layout: H is [V, K]).
                state = decay[None, :] * ht[n, h]
                v_new = torch.sigmoid(beta[b, t, h].float()) * (v[b, t, h].float() - state @ kn)
                state = state + v_new[:, None] * kn[None, :]
                ht[n, h] = state
                o[b, t, h] = state @ qn

    return o, ht


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_inputs(B, T, H, *, with_state, n_state=None, seed=42):
    torch.manual_seed(seed)
    dev = "cuda"
    q = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=dev)
    k = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=dev)
    v = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=dev)
    g = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=dev)
    A_log = torch.randn(H, dtype=torch.float32, device=dev) * 0.5
    dt_bias = torch.randn(H, D, dtype=torch.float32, device=dev) * 0.1
    # pre-sigmoid logits; kernel runs with use_beta_sigmoid_in_kernel=True
    beta = torch.randn(B, T, H, dtype=torch.bfloat16, device=dev)
    n_state = B if n_state is None else n_state
    h0 = torch.randn(n_state, H, D, D, dtype=torch.float32, device=dev) * 0.1 if with_state else None
    return q, k, v, g, beta, A_log, dt_bias, h0


def _assert_close(name, ref, actual, atol=3e-2, rtol=2e-2):
    diff = (ref.float() - actual.float()).abs()
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()
    ok = torch.allclose(ref.float(), actual.float(), atol=atol, rtol=rtol)
    assert ok, f"{name}: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}, atol={atol}, rtol={rtol}"


def _run(q, k, v, g, beta, A_log, dt_bias, h0, *, output_final_state, cu_seqlens=None):
    kwargs = {}
    if cu_seqlens is not None:
        kwargs["cu_seqlens"] = cu_seqlens
        kwargs["cu_seqlens_cpu"] = cu_seqlens.cpu()
    with torch.no_grad():
        return kda_prefill(
            q,
            k,
            v,
            g,
            beta,
            A_log=A_log,
            dt_bias=dt_bias,
            initial_state=h0,
            output_final_state=output_final_state,
            use_beta_sigmoid_in_kernel=True,
            safe_gate=True,
            lower_bound=-5.0,
            **kwargs,
        )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("B", "T", "H", "with_state", "final_state"),
    [
        pytest.param(1, 16, 1, False, True, id="B1-T16-H1-aligned"),
        pytest.param(1, 64, 2, True, True, id="B1-T64-H2-init_state"),
        pytest.param(1, 63, 1, False, False, id="B1-T63-H1-tail-no_state"),
        pytest.param(2, 63, 2, True, True, id="B2-T63-H2-tail-init_state"),
    ],
)
def test_kda_prefill_sm80_dense(B, T, H, with_state, final_state):
    q, k, v, g, beta, A_log, dt_bias, h0 = _make_inputs(B, T, H, with_state=with_state)

    o_ref, ht_ref = torch_kda_prefill_ref(q, k, v, g, beta, A_log, dt_bias, initial_state=h0)
    o_k, ht_k = _run(q, k, v, g, beta, A_log, dt_bias, h0, output_final_state=final_state)

    _assert_close("output", o_ref, o_k)
    if final_state:
        _assert_close("state", ht_ref, ht_k)
    else:
        assert ht_k is None


@pytest.mark.parametrize(
    ("cu", "H", "with_state", "final_state"),
    [
        pytest.param([0, 15, 32, 63], 2, True, True, id="cu[0,15,32,63]-H2-init_state"),
        pytest.param([0, 5, 21], 1, False, False, id="cu[0,5,21]-H1-no_state"),
    ],
)
def test_kda_prefill_sm80_varlen(cu, H, with_state, final_state):
    cu_t = torch.tensor(cu, dtype=torch.int32, device="cuda")
    total_t = cu[-1]
    q, k, v, g, beta, A_log, dt_bias, h0 = _make_inputs(1, total_t, H, with_state=with_state, n_state=len(cu) - 1)

    o_ref, ht_ref = torch_kda_prefill_ref(q, k, v, g, beta, A_log, dt_bias, initial_state=h0, cu_seqlens=cu_t)
    o_k, ht_k = _run(q, k, v, g, beta, A_log, dt_bias, h0, output_final_state=final_state, cu_seqlens=cu_t)

    _assert_close("output", o_ref, o_k)
    if final_state:
        _assert_close("state", ht_ref, ht_k)
    else:
        assert ht_k is None


def test_reference_single_token_matches_manual():
    """CPU self-check of the reference math/indexing (no kernel needed)."""
    torch.manual_seed(0)
    H = 1
    q = torch.randn(1, 1, H, D, dtype=torch.bfloat16)
    k = torch.randn(1, 1, H, D, dtype=torch.bfloat16)
    v = torch.randn(1, 1, H, D, dtype=torch.bfloat16)
    g = torch.randn(1, 1, H, D, dtype=torch.bfloat16)
    beta = torch.randn(1, 1, H, dtype=torch.bfloat16)
    A_log = torch.randn(H, dtype=torch.float32) * 0.5
    dt_bias = torch.randn(H, D, dtype=torch.float32) * 0.1
    h0 = torch.randn(1, H, D, D, dtype=torch.float32) * 0.1

    o, ht = torch_kda_prefill_ref(q, k, v, g, beta, A_log, dt_bias, initial_state=h0)

    # Manual single-token step, written from the kernel's gate/l2norm expressions.
    qv, kv = q[0, 0, 0].float(), k[0, 0, 0].float()
    qn = qv / torch.sqrt((qv * qv).sum() + 1e-6) * (D**-0.5)
    kn = kv / torch.sqrt((kv * kv).sum() + 1e-6)
    x = torch.exp(A_log) * (g[0, 0, 0].float() + dt_bias[0])
    d = torch.exp(-5.0 * torch.sigmoid(x))
    s = d[None, :] * h0[0, 0]
    vn = torch.sigmoid(beta[0, 0, 0].float()) * (v[0, 0, 0].float() - s @ kn)
    s = s + vn[:, None] * kn[None, :]
    assert torch.allclose(o[0, 0, 0], s @ qn, atol=1e-5, rtol=1e-5)
    assert torch.allclose(ht[0, 0], s, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])


def test_varlen_inference_tensor_metadata_is_not_stale():
    B, T, H = 1, 32, 1
    q, k, v, g, beta, A_log, dt_bias, _ = _make_inputs(B, T, H, with_state=False, seed=101)
    kwargs = dict(
        initial_state=None,
        output_final_state=True,
        use_beta_sigmoid_in_kernel=True,
        safe_gate=True,
        lower_bound=-5.0,
    )
    with torch.inference_mode():
        cu = torch.tensor([0, 16, T], dtype=torch.int32, device="cuda")
        o1, ht1 = kda_prefill(
            q,
            k,
            v,
            g,
            beta,
            A_log=A_log,
            dt_bias=dt_bias,
            cu_seqlens=cu,
            cu_seqlens_cpu=cu.cpu(),
            **kwargs,
        )
        cu.copy_(torch.tensor([0, 24, T], dtype=torch.int32, device="cuda"))
        o2, ht2 = kda_prefill(
            q,
            k,
            v,
            g,
            beta,
            A_log=A_log,
            dt_bias=dt_bias,
            cu_seqlens=cu,
            cu_seqlens_cpu=cu.cpu(),
            **kwargs,
        )
        fresh = torch.tensor([0, 24, T], dtype=torch.int32, device="cuda")
        o3, ht3 = kda_prefill(
            q,
            k,
            v,
            g,
            beta,
            A_log=A_log,
            dt_bias=dt_bias,
            cu_seqlens=fresh,
            cu_seqlens_cpu=fresh.cpu(),
            **kwargs,
        )
        torch.cuda.synchronize()
    _assert_close("mutated inference o", o3, o2)
    _assert_close("mutated inference ht", ht3, ht2)


def test_rejects_misaligned_input_views():
    B, T, H = 1, 16, 1
    q, k, v, g, beta, A_log, dt_bias, _ = _make_inputs(B, T, H, with_state=False, seed=102)
    flat = torch.empty(q.numel() + 1, dtype=q.dtype, device=q.device)
    q_misaligned = flat[1:].view_as(q)
    with pytest.raises(ValueError, match="16-byte aligned"):
        kda_prefill(
            q_misaligned,
            k,
            v,
            g,
            beta,
            A_log=A_log,
            dt_bias=dt_bias,
            initial_state=None,
            output_final_state=False,
            use_beta_sigmoid_in_kernel=True,
            safe_gate=True,
            lower_bound=-5.0,
        )


def test_dense_tail_padding_excludes_padded_rows_from_gate():
    """icavan P1: T=1 dense must match packed [0,1] final state (exp(-2.5))."""
    B, T, H = 1, 1, 1
    q = torch.zeros(B, T, H, D, dtype=torch.bfloat16, device="cuda")
    k = torch.zeros(B, T, H, D, dtype=torch.bfloat16, device="cuda")
    v = torch.zeros(B, T, H, D, dtype=torch.bfloat16, device="cuda")
    g = torch.zeros(B, T, H, D, dtype=torch.bfloat16, device="cuda")
    beta = torch.zeros(B, T, H, dtype=torch.bfloat16, device="cuda")
    A_log = torch.full((H,), -16.0, dtype=torch.float32, device="cuda")
    dt_bias = torch.zeros(H, D, dtype=torch.float32, device="cuda")
    h0 = torch.ones(1, H, D, D, dtype=torch.float32, device="cuda")

    _, h_dense = _run(q, k, v, g, beta, A_log, dt_bias, h0, output_final_state=True)
    cu = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    _, h_packed = _run(q, k, v, g, beta, A_log, dt_bias, h0, output_final_state=True, cu_seqlens=cu)
    expected = torch.full_like(h0, 0.0820849986238988)
    _assert_close("dense tail vs packed state", h_packed, h_dense, atol=1e-4, rtol=1e-4)
    _assert_close("dense tail state vs exp(-2.5)", expected, h_dense, atol=1e-4, rtol=1e-4)


def test_state_offsets_survive_2gib_boundary():
    """icavan P1: K2 state reads/writes must use 64-bit offsets around 2^31."""
    if torch.cuda.get_device_properties(0).total_memory < 24 * 1024**3:
        pytest.skip("boundary test requires >=24 GiB GPU memory")

    N, T, H = 2049, 1, 64
    assert N * H * D * D > 2**31
    q = torch.zeros(N, T, H, D, dtype=torch.bfloat16, device="cuda")
    k = torch.zeros(N, T, H, D, dtype=torch.bfloat16, device="cuda")
    v = torch.zeros(N, T, H, D, dtype=torch.bfloat16, device="cuda")
    g = torch.zeros(N, T, H, D, dtype=torch.bfloat16, device="cuda")
    beta = torch.zeros(N, T, H, dtype=torch.bfloat16, device="cuda")
    A_log = torch.zeros(H, dtype=torch.float32, device="cuda")
    dt_bias = torch.zeros(H, D, dtype=torch.float32, device="cuda")

    h0 = torch.zeros(N, H, D, D, dtype=torch.float32, device="cuda")
    samples = [
        ((0, 0, 0, 0), 2.0),
        ((2048, 0, 0, 0), 1.5),
        ((2048, 0, D - 1, D - 1), 0.5),
        ((2048, H - 1, D - 1, D - 1), 0.25),
        ((2048, 0, 1, 0), 0.0),
    ]
    for idx, value in samples:
        h0[idx] = value

    _, ht = _run(q, k, v, g, beta, A_log, dt_bias, h0, output_final_state=True)
    decay = float(torch.exp(torch.tensor(-2.5, dtype=torch.float64)))
    for idx, value in samples:
        actual = ht[idx].item()
        expected = value * decay
        assert abs(actual - expected) <= 1e-4 + 1e-3 * abs(expected), (
            f"boundary sample {idx}: actual={actual}, expected={expected}"
        )


def test_long_context_fp32_state_accumulator_preserves_decay():
    """icavan P1: per-chunk BF16 state rounding erased tiny decay over T=8192."""
    T = 8192
    q = torch.zeros(1, T, 1, D, dtype=torch.bfloat16, device="cuda")
    k = torch.zeros(1, T, 1, D, dtype=torch.bfloat16, device="cuda")
    v = torch.zeros(1, T, 1, D, dtype=torch.bfloat16, device="cuda")
    g = torch.full((1, T, 1, D), -11.0, dtype=torch.bfloat16, device="cuda")
    beta = torch.zeros(1, T, 1, dtype=torch.bfloat16, device="cuda")
    A_log = torch.zeros(1, dtype=torch.float32, device="cuda")
    dt_bias = torch.zeros(1, D, dtype=torch.float32, device="cuda")
    h0 = torch.ones(1, 1, D, D, dtype=torch.float32, device="cuda")

    _, h = _run(q, k, v, g, beta, A_log, dt_bias, h0, output_final_state=True)
    sig = 1.0 / (1.0 + torch.exp(torch.tensor(11.0, dtype=torch.float64)))
    expected_value = torch.exp(torch.tensor(-5.0 * float(sig) * T, dtype=torch.float64))
    expected = torch.full_like(h0, float(expected_value))
    _assert_close("long-context decayed state", expected, h, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize(
    ("cu", "match"),
    [
        ([0, 1073741824], "packed T=16"),
        ([0, 8, 8, 16], "non-empty"),
        ([4, 16], "start at 0"),
    ],
)
def test_rejects_invalid_varlen_offsets_before_expansion(cu, match):
    B, T, H = 1, 16, 1
    q, k, v, g, beta, A_log, dt_bias, _ = _make_inputs(B, T, H, with_state=False, seed=103)
    cu_t = torch.tensor(cu, dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match=match):
        _run(
            q,
            k,
            v,
            g,
            beta,
            A_log,
            dt_bias,
            None,
            output_final_state=False,
            cu_seqlens=cu_t,
        )


def _shape_workspace_stats(total_tiles: int, total_tokens: int, H: int):
    return (
        total_tiles * H * _KDA_CHUNK * _KDA_D,
        total_tiles * H * _KDA_CHUNK * _KDA_CHUNK,
        total_tiles * H * _KDA_D,
        total_tokens * H,
    )


def test_workspace_addressability_accepts_last_aligned_shape_below_2gib() -> None:
    total_tiles = 16383
    total_tokens = total_tiles * _KDA_CHUNK
    n_qk, _n_cc, _n_gt, _n_beta = _shape_workspace_stats(total_tiles, total_tokens, 64)
    assert n_qk <= (1 << 31) - 1
    _check_workspace_extents(total_tiles, total_tokens, 64)
    # One more full tile makes n_qk exactly 2**31, the first unaddressable extent.
    boundary_tiles = total_tiles + 1
    boundary_tokens = boundary_tiles * _KDA_CHUNK
    assert _shape_workspace_stats(boundary_tiles, boundary_tokens, 64)[0] == 1 << 31
    with pytest.raises(ValueError, match="32-bit workspace addressing"):
        _check_workspace_extents(boundary_tiles, boundary_tokens, 64)


def test_workspace_addressability_rejects_dense_token_offset_overflow_shape_only() -> None:
    # B=1, T=262160, H=64, D=128: last full tile starts at the 2**31-element
    # boundary; the padded n_qk extent is 2,147,614,720 (> INT32_MAX).
    B, T, H = 1, 262160, 64
    total_tiles = B * ((T + _KDA_CHUNK - 1) // _KDA_CHUNK)
    n_qk, *_ = _shape_workspace_stats(total_tiles, B * T, H)
    assert n_qk == 2_147_614_720
    with pytest.raises(ValueError, match="32-bit workspace addressing"):
        _check_workspace_extents(total_tiles, B * T, H)


def test_workspace_addressability_rejects_padded_packed_short_workspace_shape_only() -> None:
    # 16,385 one-token packed sequences at H=64: raw q is only 134,225,920
    # elements, but CHUNK=16 rounding makes each Q/K scratch view exceed 2**31.
    seqs, H = 16385, 64
    total_tiles = seqs  # one tile per one-token sequence
    total_tokens = seqs * _KDA_CHUNK  # padded total_aligned used for workspaces
    raw_q_numel = seqs * H * _KDA_D
    assert raw_q_numel < (1 << 31)
    n_qk, *_ = _shape_workspace_stats(total_tiles, total_tokens, H)
    assert n_qk > (1 << 31) - 1
    with pytest.raises(ValueError, match="32-bit workspace addressing"):
        _check_workspace_extents(total_tiles, total_tokens, H)


def test_sm80_prefill_rejects_partial_out_v_overlap():
    B, T, H = 1, 32, 1
    q, k, v, g, beta, A_log, dt_bias, h0 = _make_inputs(B, T, H, with_state=False)
    numel = v.numel()
    buf = torch.randn(numel + 2048, device="cuda", dtype=torch.bfloat16)
    v_view = buf[:numel].view_as(v)
    out = buf[2048 : 2048 + numel].view_as(v)
    with pytest.raises(ValueError, match="overlap v"):
        kda_prefill(
            q,
            k,
            v_view,
            g,
            beta,
            A_log=A_log,
            dt_bias=dt_bias,
            initial_state=h0,
            output_final_state=True,
            use_beta_sigmoid_in_kernel=True,
            safe_gate=True,
            lower_bound=-5.0,
            out=out,
        )


def test_sm80_prefill_accepts_exact_inplace_out_v():
    B, T, H = 1, 32, 1
    q, k, v, g, beta, A_log, dt_bias, h0 = _make_inputs(B, T, H, with_state=False, seed=43)
    o_ref, ht_ref = _run(q, k, v, g, beta, A_log, dt_bias, h0, output_final_state=True)
    v_alias = v.clone()
    with torch.no_grad():
        o_got, ht_got = kda_prefill(
            q,
            k,
            v_alias,
            g,
            beta,
            A_log=A_log,
            dt_bias=dt_bias,
            initial_state=h0,
            output_final_state=True,
            use_beta_sigmoid_in_kernel=True,
            safe_gate=True,
            lower_bound=-5.0,
            out=v_alias,
        )
    assert torch.equal(o_got, o_ref)
    _assert_close("state", ht_ref, ht_got)


def test_sm80_prefill_rejects_cuda_graph_capture():
    B, T, H = 1, 16, 1
    q, k, v, g, beta, A_log, dt_bias, h0 = _make_inputs(B, T, H, with_state=False, seed=44)
    _run(q, k, v, g, beta, A_log, dt_bias, h0, output_final_state=True)
    graph = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="CUDA graph capture"), torch.cuda.graph(graph):
        _run(q, k, v, g, beta, A_log, dt_bias, h0, output_final_state=True)


def test_dispatch_launch_options_match_real_backend_signatures():
    from cula.kda.flashkda import _validate_launch_options_for_backend
    from cula.ops.kda.sm80 import fwd as sm80_fwd
    from cula.ops.kda.sm90 import fwd as sm90_fwd

    q = torch.zeros(1, 16, 1, D, dtype=torch.bfloat16)
    v = torch.zeros_like(q)
    out = torch.empty_like(q)
    _validate_launch_options_for_backend(sm80_fwd, True, q, out, -5.0, v)
    _validate_launch_options_for_backend(sm90_fwd, False, q, out, -5.0, v)


def test_sm80_prefill_dense_16_tokens_existing_dispatch_path():
    B, T, H = 1, 16, 1
    q, k, v, g, beta, A_log, dt_bias, h0 = _make_inputs(B, T, H, with_state=False, seed=45)
    o_ref, ht_ref = torch_kda_prefill_ref(q, k, v, g, beta, A_log, dt_bias, initial_state=h0)
    o_got, ht_got = _run(q, k, v, g, beta, A_log, dt_bias, h0, output_final_state=True)
    _assert_close("output", o_ref, o_got)
    _assert_close("state", ht_ref, ht_got)


def test_sm80_prefill_rejects_shifted_state_overlap():
    B, T, H = 2, 16, 1
    q, k, v, g, beta, A_log, dt_bias, _ = _make_inputs(B, T, H, with_state=False, seed=46)
    pool = torch.randn(3, H, D, D, device="cuda", dtype=torch.float32)
    before = pool.clone()
    with pytest.raises(ValueError, match="initial_state must not overlap final_state"):
        kda_prefill(
            q,
            k,
            v,
            g,
            beta,
            A_log=A_log,
            dt_bias=dt_bias,
            initial_state=pool[:2],
            final_state=pool[1:],
            output_final_state=True,
            use_beta_sigmoid_in_kernel=True,
            safe_gate=True,
            lower_bound=-5.0,
        )
    assert torch.equal(pool, before)


def test_sm80_prefill_accepts_exact_inplace_state():
    B, T, H = 2, 16, 1
    q, k, v, g, beta, A_log, dt_bias, h0 = _make_inputs(B, T, H, with_state=True, seed=47)
    o_ref, ht_ref = _run(q, k, v, g, beta, A_log, dt_bias, h0.clone(), output_final_state=True)
    h_alias = h0.clone()
    with torch.no_grad():
        o_got, ht_got = kda_prefill(
            q,
            k,
            v,
            g,
            beta,
            A_log=A_log,
            dt_bias=dt_bias,
            initial_state=h_alias,
            final_state=h_alias,
            output_final_state=True,
            use_beta_sigmoid_in_kernel=True,
            safe_gate=True,
            lower_bound=-5.0,
        )
    _assert_close("output", o_ref, o_got)
    _assert_close("state", ht_ref, ht_got)


@pytest.mark.parametrize("kind", ["out_final", "v_final", "out_initial"])
def test_sm80_prefill_rejects_io_state_overlaps(kind: str):
    B, T, H = 1, 16, 1
    q, k, v, g, beta, A_log, dt_bias, _ = _make_inputs(B, T, H, with_state=False, seed=48)
    out_bytes = B * T * H * D * 2
    state_bytes = H * D * D * 4
    buf = torch.zeros(max(out_bytes, state_bytes), device="cuda", dtype=torch.uint8)
    state_alias = buf[:state_bytes].view(torch.float32).view(1, H, D, D)
    io_alias = buf[:out_bytes].view(torch.bfloat16).view(B, T, H, D)
    before = buf.clone()
    kwargs = dict(
        A_log=A_log,
        dt_bias=dt_bias,
        output_final_state=True,
        use_beta_sigmoid_in_kernel=True,
        safe_gate=True,
        lower_bound=-5.0,
    )
    if kind == "out_final":
        kwargs.update(final_state=state_alias, out=io_alias)
        match = "out must not overlap final_state"
    elif kind == "v_final":
        kwargs.update(final_state=state_alias)
        v = io_alias
        match = "v must not overlap final_state"
    else:
        kwargs.update(initial_state=state_alias, final_state=torch.empty_like(state_alias), out=io_alias)
        match = "out must not overlap initial_state"
    with pytest.raises(ValueError, match=match):
        kda_prefill(q, k, v, g, beta, **kwargs)
    assert torch.equal(buf, before)


def test_sm80_prefill_accepts_exact_inplace_out_v_and_state_with_tail():
    B, T, H = 1, 17, 1
    q, k, v, g, beta, A_log, dt_bias, h0 = _make_inputs(B, T, H, with_state=True, seed=49)
    o_ref, ht_ref = _run(q, k, v, g, beta, A_log, dt_bias, h0.clone(), output_final_state=True)
    v_alias = v.clone()
    h_alias = h0.clone()
    with torch.no_grad():
        o_got, ht_got = kda_prefill(
            q,
            k,
            v_alias,
            g,
            beta,
            A_log=A_log,
            dt_bias=dt_bias,
            initial_state=h_alias,
            final_state=h_alias,
            output_final_state=True,
            use_beta_sigmoid_in_kernel=True,
            safe_gate=True,
            lower_bound=-5.0,
            out=v_alias,
        )
    _assert_close("output", o_ref, o_got)
    _assert_close("state", ht_ref, ht_got)


def test_sm80_prefill_accepts_exact_inplace_out_v_and_state_varlen():
    T, H = 21, 1
    q, k, v, g, beta, A_log, dt_bias, h0 = _make_inputs(1, T, H, with_state=True, n_state=2, seed=50)
    cu = torch.tensor([0, 5, 21], device="cuda", dtype=torch.int32)
    o_ref, ht_ref = _run(q, k, v, g, beta, A_log, dt_bias, h0.clone(), output_final_state=True, cu_seqlens=cu)
    v_alias = v.clone()
    h_alias = h0.clone()
    with torch.no_grad():
        o_got, ht_got = kda_prefill(
            q,
            k,
            v_alias,
            g,
            beta,
            A_log=A_log,
            dt_bias=dt_bias,
            initial_state=h_alias,
            final_state=h_alias,
            output_final_state=True,
            use_beta_sigmoid_in_kernel=True,
            safe_gate=True,
            lower_bound=-5.0,
            cu_seqlens=cu,
            cu_seqlens_cpu=cu.cpu(),
            out=v_alias,
        )
    _assert_close("output", o_ref, o_got)
    _assert_close("state", ht_ref, ht_got)
