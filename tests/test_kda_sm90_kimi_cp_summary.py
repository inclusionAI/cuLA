# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Hopper SM90 native Kimi-CP forward and backward summary kernel tests."""

from __future__ import annotations

import math

import pytest
import torch

from cula.ops.kda.sm90.cp import compose as sc
from cula.ops.kda.sm90.cp import summary_bwd as sb
from cula.ops.kda.sm90.cp import summary_fwd as sf


def _rel_err(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-8)).item()


def _ref_summary_fwd(
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    allow_neg_eigval: bool = False,
    gate_domain: str = "log",
) -> tuple[torch.Tensor, torch.Tensor]:
    T, H, K = k.shape
    V = v.shape[-1]
    device = k.device
    kf, vf = k.double(), v.double()
    gf = g.double() * (math.log(2.0) if gate_domain == "log2" else 1.0)
    bf = beta.double() * (2.0 if allow_neg_eigval else 1.0)
    S = torch.zeros(H, V, K, dtype=torch.float64, device=device)
    M = torch.eye(K, dtype=torch.float64, device=device).unsqueeze(0).expand(H, K, K).clone()
    for t in range(T):
        decay = torch.exp(gf[t])
        kt, vt, bt = kf[t], vf[t], bf[t].unsqueeze(-1)
        S_dec = S * decay.unsqueeze(1)
        M_dec = M * decay.unsqueeze(1)
        sk = torch.einsum("hvk,hk->hv", S_dec, kt)
        S = S_dec + torch.einsum("hv,hk->hvk", (vt - sk) * bt, kt)
        mk = torch.einsum("hjk,hk->hj", M_dec, kt)
        M = M_dec - torch.einsum("hj,hk->hjk", mk * bt, kt)
    return S.float(), M.float()


def _ref_summary_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    dO: torch.Tensor,
    *,
    scale: float,
    allow_neg_eigval: bool = False,
    gate_domain: str = "log",
) -> tuple[torch.Tensor, torch.Tensor]:
    T, H, K = k.shape
    V = dO.shape[-1]
    device = k.device
    qf, kf, dof = q.double() * float(scale), k.double(), dO.double()
    gf = g.double() * (math.log(2.0) if gate_domain == "log2" else 1.0)
    bf = beta.double() * (2.0 if allow_neg_eigval else 1.0)
    G = torch.zeros(H, V, K, dtype=torch.float64, device=device)
    MT = torch.eye(K, dtype=torch.float64, device=device).unsqueeze(0).expand(H, K, K).clone()
    for t in range(T - 1, -1, -1):
        decay = torch.exp(gf[t])
        kt, qt, dot, bt = kf[t], qf[t], dof[t], bf[t].unsqueeze(-1)
        G = G + torch.einsum("hv,hk->hvk", dot, qt)
        gk = torch.einsum("hvk,hk->hv", G, kt)
        G = (G - torch.einsum("hv,hk->hvk", gk * bt, kt)) * decay.unsqueeze(1)
        mk = torch.einsum("hjk,hk->hj", MT, kt)
        MT = (MT - torch.einsum("hj,hk->hjk", mk * bt, kt)) * decay.unsqueeze(1)
    return G.float(), MT.float()


@pytest.fixture
def ieee_fp32_matmul():
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


@pytest.mark.sm90_only
@pytest.mark.cula_fast
@pytest.mark.parametrize(
    "T,allow_neg,decay_mode,gate_domain,num_segments,scale",
    [
        (1, False, "normal", "log", 1, None),
        (7, False, "normal", "log", 1, None),
        (15, False, "weak01", "log", 1, None),
        (16, False, "normal", "log", 1, 0.125),
        (17, True, "normal", "log", 1, None),
        (33, False, "weak01", "log", 1, None),
        (33, True, "weak01", "log", 1, None),
        (33, False, "normal", "log2", 1, None),
        (33, False, "strong", "log", 1, None),
        (127, False, "weak0001", "log", 1, None),
        (257, False, "weak01", "log", 4, None),
        (257, True, "weak01", "log", 4, None),
    ],
)
def test_sm90_kimi_cp_summaries_match_fp64_oracle(
    ieee_fp32_matmul, T, allow_neg, decay_mode, gate_domain, num_segments, scale
):
    del ieee_fp32_matmul
    device = torch.device("cuda")
    H, D = 4, 128
    torch.manual_seed(202612 + T + (100 if allow_neg else 0))
    q = torch.nn.functional.normalize(torch.randn(T, H, D, device=device), dim=-1).bfloat16()
    k = torch.nn.functional.normalize(torch.randn(T, H, D, device=device), dim=-1).bfloat16()
    v = torch.randn(T, H, D, device=device, dtype=torch.bfloat16)
    dO = torch.randn(T, H, D, device=device, dtype=torch.bfloat16)
    if decay_mode == "normal":
        g = -(0.01 + 0.04 * torch.rand(T, H, D, device=device))
    elif decay_mode == "weak01":
        g = -0.01 * torch.ones(T, H, D, device=device)
    elif decay_mode == "weak0001":
        g = -0.0001 * torch.ones(T, H, D, device=device)
    else:
        g = -8.0 * torch.ones(T, H, D, device=device)
    beta = torch.sigmoid(torch.randn(T, H, device=device))

    H_out, M_out = sf.kda_summary_fwd_sm90(
        k, v, g, beta, allow_neg_eigval=allow_neg, gate_domain=gate_domain, num_segments=num_segments
    )
    H_ref, M_ref = _ref_summary_fwd(k, v, g, beta, allow_neg_eigval=allow_neg, gate_domain=gate_domain)
    assert H_out.dtype == M_out.dtype == torch.float32
    assert torch.isfinite(H_out).all() and torch.isfinite(M_out).all()
    assert _rel_err(H_out, H_ref) < 1.5e-2
    assert _rel_err(M_out, M_ref) < 1.5e-2

    sc = D**-0.5 if scale is None else scale
    G_out, MT_out = sb.kda_summary_bwd_sm90(
        q, k, g, beta, dO, scale=scale, allow_neg_eigval=allow_neg, gate_domain=gate_domain, num_segments=num_segments
    )
    G_ref, MT_ref = _ref_summary_bwd(q, k, g, beta, dO, scale=sc, allow_neg_eigval=allow_neg, gate_domain=gate_domain)
    assert G_out.dtype == MT_out.dtype == torch.float32
    assert torch.isfinite(G_out).all() and torch.isfinite(MT_out).all()
    assert _rel_err(G_out, G_ref) < 1.5e-2
    assert _rel_err(MT_out, MT_ref) < 1.5e-2
    assert _rel_err(MT_out, M_out.transpose(-1, -2)) < 1.5e-2


@pytest.mark.sm90_only
@pytest.mark.cula_fast
def test_sm90_kimi_cp_summaries_compile_cache_invariant_to_span_length(ieee_fp32_matmul):
    del ieee_fp32_matmul
    device = torch.device("cuda")
    H, D = 6, 128

    def run_for_len(T, neg, gdom):
        q = torch.nn.functional.normalize(torch.randn(T, H, D, device=device), dim=-1).bfloat16()
        k = torch.nn.functional.normalize(torch.randn(T, H, D, device=device), dim=-1).bfloat16()
        v = torch.randn(T, H, D, device=device, dtype=torch.bfloat16)
        dO = torch.randn(T, H, D, device=device, dtype=torch.bfloat16)
        g = -(0.01 + 0.04 * torch.rand(T, H, D, device=device))
        beta = torch.sigmoid(torch.randn(T, H, device=device))
        sf.kda_summary_fwd_sm90(k, v, g, beta, allow_neg_eigval=neg, gate_domain=gdom)
        sb.kda_summary_bwd_sm90(q, k, g, beta, dO, allow_neg_eigval=neg, gate_domain=gdom)

    run_for_len(17, False, "log")
    fwd_k1_n, fwd_scan_n = len(sf._K1_CACHE), len(sf._SCAN_CACHE)
    bwd_k1_n, bwd_scan_n = len(sb._K1_CACHE), len(sb._SCAN_CACHE)
    for T, neg, gdom in ((1, False, "log"), (64, True, "log2"), (257, False, "log"), (1024, True, "log")):
        run_for_len(T, neg, gdom)
    assert (len(sf._K1_CACHE), len(sf._SCAN_CACHE)) == (fwd_k1_n, fwd_scan_n)
    assert (len(sb._K1_CACHE), len(sb._SCAN_CACHE)) == (bwd_k1_n, bwd_scan_n)


@pytest.mark.sm90_only
@pytest.mark.cula_fast
def test_sm90_kimi_cp_summaries_cuda_graph_capture_and_replay(ieee_fp32_matmul):
    del ieee_fp32_matmul
    device = torch.device("cuda")
    T, H, D = 1024, 4, 128
    torch.manual_seed(909)
    q = torch.nn.functional.normalize(torch.randn(T, H, D, device=device), dim=-1).bfloat16()
    k = torch.nn.functional.normalize(torch.randn(T, H, D, device=device), dim=-1).bfloat16()
    v = torch.randn(T, H, D, device=device, dtype=torch.bfloat16)
    g = -(0.01 + 0.04 * torch.rand(T, H, D, device=device))
    beta = torch.sigmoid(torch.randn(T, H, device=device))
    dO = torch.randn(T, H, D, device=device, dtype=torch.bfloat16)

    H_eager, M_eager = sf.kda_summary_fwd_sm90(k, v, g, beta)
    G_eager, MT_eager = sb.kda_summary_bwd_sm90(q, k, g, beta, dO)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            sf.kda_summary_fwd_sm90(k, v, g, beta)
            sb.kda_summary_bwd_sm90(q, k, g, beta, dO)
    torch.cuda.current_stream().wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=s):
        H_g, M_g = sf.kda_summary_fwd_sm90(k, v, g, beta)
        G_g, MT_g = sb.kda_summary_bwd_sm90(q, k, g, beta, dO)
    graph.replay()
    torch.cuda.synchronize()

    torch.testing.assert_close(H_g, H_eager, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(M_g, M_eager, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(G_g, G_eager, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(MT_g, MT_eager, rtol=1e-5, atol=1e-5)


@pytest.mark.sm90_only
@pytest.mark.cula_fast
def test_sm90_kimi_cp_summaries_reject_tf32_composition():
    device = torch.device("cuda")
    T, H, D = 16, 2, 128
    q = torch.randn(T, H, D, device=device, dtype=torch.bfloat16)
    g = -0.01 * torch.ones(T, H, D, device=device, dtype=torch.float32)
    beta = torch.full((T, H), 0.5, device=device, dtype=torch.float32)
    prev = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        with pytest.raises(RuntimeError, match="IEEE FP32"):
            sf.kda_summary_fwd_sm90(q, q, g, beta)
        with pytest.raises(RuntimeError, match="IEEE FP32"):
            sb.kda_summary_bwd_sm90(q, q, g, beta, q)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


@pytest.mark.sm90_only
@pytest.mark.cula_fast
def test_sm90_kimi_cp_summaries_mixed_extreme_decay_fallback(ieee_fp32_matmul):
    """Same-tile mix of strong (-8.0) and ultra-weak (-1e-4) channels triggers overflow-free fallback."""
    del ieee_fp32_matmul
    device = torch.device("cuda")
    T, H, D = 193, 4, 128
    torch.manual_seed(202699)
    q = torch.nn.functional.normalize(torch.randn(T, H, D, device=device), dim=-1).bfloat16()
    k = torch.nn.functional.normalize(torch.randn(T, H, D, device=device), dim=-1).bfloat16()
    v = torch.randn(T, H, D, device=device, dtype=torch.bfloat16)
    dO = torch.randn(T, H, D, device=device, dtype=torch.bfloat16)
    g = torch.full((T, H, D), -1e-4, device=device, dtype=torch.float32)
    g[:, :, :32] = -8.0
    beta = torch.sigmoid(torch.randn(T, H, device=device))

    H_out, M_out = sf.kda_summary_fwd_sm90(k, v, g, beta, num_segments=2)
    H_ref, M_ref = _ref_summary_fwd(k, v, g, beta)
    assert torch.isfinite(H_out).all() and torch.isfinite(M_out).all()
    assert _rel_err(H_out, H_ref) < 1.5e-2
    assert _rel_err(M_out, M_ref) < 1.5e-2

    sc = D**-0.5
    G_out, MT_out = sb.kda_summary_bwd_sm90(q, k, g, beta, dO, scale=sc, num_segments=2)
    G_ref, MT_ref = _ref_summary_bwd(q, k, g, beta, dO, scale=sc)
    assert torch.isfinite(G_out).all() and torch.isfinite(MT_out).all()
    assert _rel_err(G_out, G_ref) < 1.5e-2
    assert _rel_err(MT_out, MT_ref) < 1.5e-2
    assert _rel_err(MT_out, M_out.transpose(-1, -2)) < 1.5e-2


@pytest.mark.sm90_only
@pytest.mark.cula_fast
@pytest.mark.parametrize("H", [1, 3, 8, 12, 24, 32, 48, 64])
def test_sm90_kimi_cp_summaries_arbitrary_heads_noncontig_and_bf16_beta(ieee_fp32_matmul, H):
    """Cover odd/multi-wave head counts (incl. H=24 dual-chain), non-contiguous views, and BF16 beta."""
    del ieee_fp32_matmul
    device = torch.device("cuda")
    T = 1025 if H == 24 else 129
    D = 128
    torch.manual_seed(3000 + H)
    # Create strided non-contiguous views via slicing (step 2 along T)
    q_full = torch.nn.functional.normalize(torch.randn(2 * T, H, D, device=device), dim=-1).bfloat16()
    k_full = torch.nn.functional.normalize(torch.randn(2 * T, H, D, device=device), dim=-1).bfloat16()
    v_full = torch.randn(2 * T, H, D, device=device, dtype=torch.bfloat16)
    do_full = torch.randn(2 * T, H, D, device=device, dtype=torch.bfloat16)
    g_full = -(0.01 + 0.04 * torch.rand(2 * T, H, D, device=device))
    b_full = torch.sigmoid(torch.randn(2 * T, H, device=device)).bfloat16()

    q, k, v, dO, g, beta = q_full[::2], k_full[::2], v_full[::2], do_full[::2], g_full[::2], b_full[::2]
    assert not k.is_contiguous() and beta.dtype == torch.bfloat16

    H_out, M_out = sf.kda_summary_fwd_sm90(k, v, g, beta)
    G_out, MT_out = sb.kda_summary_bwd_sm90(q, k, g, beta, dO)
    assert H_out.shape == (H, D, D) and M_out.shape == (H, D, D)
    assert G_out.shape == (H, D, D) and MT_out.shape == (H, D, D)
    assert torch.isfinite(H_out).all() and torch.isfinite(M_out).all()
    assert torch.isfinite(G_out).all() and torch.isfinite(MT_out).all()
    assert _rel_err(MT_out, M_out.transpose(-1, -2)) < 1.5e-2
    if H <= 8:
        H_ref, M_ref = _ref_summary_fwd(k, v, g, beta)
        G_ref, MT_ref = _ref_summary_bwd(q, k, g, beta, dO, scale=D**-0.5)
        assert _rel_err(H_out, H_ref) < 1.5e-2
        assert _rel_err(M_out, M_ref) < 1.5e-2
        assert _rel_err(G_out, G_ref) < 1.5e-2
        assert _rel_err(MT_out, MT_ref) < 1.5e-2


@pytest.mark.sm90_only
@pytest.mark.cula_fast
@pytest.mark.parametrize("decay_val", [-0.01, -0.001, -0.0001])
def test_sm90_kimi_cp_summaries_64_rank_weak_decay_cascade(ieee_fp32_matmul, decay_val):
    """64-rank CP cascade composition in IEEE FP32 must match exact FP64 monolithic oracle."""
    del ieee_fp32_matmul
    device = torch.device("cuda")
    ranks, chunk_t, H, D = 64, 16, 4, 128
    T = ranks * chunk_t
    torch.manual_seed(6400 + int(-decay_val * 1e5))
    q = torch.nn.functional.normalize(torch.randn(T, H, D, device=device), dim=-1).bfloat16()
    k = torch.nn.functional.normalize(torch.randn(T, H, D, device=device), dim=-1).bfloat16()
    v = torch.randn(T, H, D, device=device, dtype=torch.bfloat16) * 0.1
    dO = torch.randn(T, H, D, device=device, dtype=torch.bfloat16) * 0.1
    g = torch.full((T, H, D), decay_val, device=device, dtype=torch.float32)
    beta = torch.rand(T, H, device=device, dtype=torch.float32) * 0.3 + 0.05

    # Forward left-to-right 64-rank cascade
    H_acc, M_acc = sf.kda_summary_fwd_sm90(k[:chunk_t], v[:chunk_t], g[:chunk_t], beta[:chunk_t])
    for r in range(1, ranks):
        s, e = r * chunk_t, (r + 1) * chunk_t
        Hr, Mr = sf.kda_summary_fwd_sm90(k[s:e], v[s:e], g[s:e], beta[s:e])
        H_acc = torch.matmul(H_acc, Mr) + Hr
        M_acc = torch.matmul(M_acc, Mr)

    # Backward right-to-left 64-rank cascade
    sc = D**-0.5
    s0, e0 = (ranks - 1) * chunk_t, T
    G_acc, MT_acc = sb.kda_summary_bwd_sm90(q[s0:e0], k[s0:e0], g[s0:e0], beta[s0:e0], dO[s0:e0], scale=sc)
    for r in range(ranks - 2, -1, -1):
        s, e = r * chunk_t, (r + 1) * chunk_t
        Gr, MTr = sb.kda_summary_bwd_sm90(q[s:e], k[s:e], g[s:e], beta[s:e], dO[s:e], scale=sc)
        G_acc = torch.matmul(G_acc, MTr) + Gr
        MT_acc = torch.matmul(MT_acc, MTr)

    H_ref, M_ref = _ref_summary_fwd(k, v, g, beta)
    G_ref, MT_ref = _ref_summary_bwd(q, k, g, beta, dO, scale=sc)
    assert _rel_err(H_acc, H_ref) < 2.5e-2
    assert _rel_err(M_acc, M_ref) < 2.5e-2
    assert _rel_err(G_acc, G_ref) < 2.5e-2
    assert _rel_err(MT_acc, MT_ref) < 2.5e-2
    assert _rel_err(MT_acc, M_acc.transpose(-1, -2)) < 2.5e-2


@pytest.mark.sm90_only
@pytest.mark.cula_fast
def test_sm90_kimi_cp_summaries_multistream_and_multigraph_isolation(ieee_fp32_matmul):
    """Concurrent CUDA streams and multi-T CUDA Graphs must be race-free and bitwise deterministic."""
    del ieee_fp32_matmul
    device = torch.device("cuda")
    H, D = 8, 128
    torch.manual_seed(777)

    def make_inputs(T):
        q = torch.nn.functional.normalize(torch.randn(T, H, D, device=device), dim=-1).bfloat16()
        k = torch.nn.functional.normalize(torch.randn(T, H, D, device=device), dim=-1).bfloat16()
        v = torch.randn(T, H, D, device=device, dtype=torch.bfloat16)
        dO = torch.randn(T, H, D, device=device, dtype=torch.bfloat16)
        g = -(0.01 + 0.04 * torch.rand(T, H, D, device=device))
        beta = torch.sigmoid(torch.randn(T, H, device=device))
        return q, k, v, g, beta, dO

    in_a = make_inputs(257)
    in_b = make_inputs(1025)

    # Eager reference + bitwise determinism check
    Ha_1, Ma_1 = sf.kda_summary_fwd_sm90(in_a[1], in_a[2], in_a[3], in_a[4])
    Ha_2, Ma_2 = sf.kda_summary_fwd_sm90(in_a[1], in_a[2], in_a[3], in_a[4])
    Ga_1, MTa_1 = sb.kda_summary_bwd_sm90(in_a[0], in_a[1], in_a[3], in_a[4], in_a[5])
    Ga_2, MTa_2 = sb.kda_summary_bwd_sm90(in_a[0], in_a[1], in_a[3], in_a[4], in_a[5])
    assert torch.equal(Ha_1, Ha_2) and torch.equal(Ma_1, Ma_2)
    assert torch.equal(Ga_1, Ga_2) and torch.equal(MTa_1, MTa_2)

    Hb_ref, Mb_ref = sf.kda_summary_fwd_sm90(in_b[1], in_b[2], in_b[3], in_b[4])
    Gb_ref, MTb_ref = sb.kda_summary_bwd_sm90(in_b[0], in_b[1], in_b[3], in_b[4], in_b[5])

    # Concurrent 2-stream execution
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    s1.wait_stream(torch.cuda.current_stream())
    s2.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s1):
        Ha_s, Ma_s = sf.kda_summary_fwd_sm90(in_a[1], in_a[2], in_a[3], in_a[4])
        Ga_s, MTa_s = sb.kda_summary_bwd_sm90(in_a[0], in_a[1], in_a[3], in_a[4], in_a[5])
    with torch.cuda.stream(s2):
        Hb_s, Mb_s = sf.kda_summary_fwd_sm90(in_b[1], in_b[2], in_b[3], in_b[4])
        Gb_s, MTb_s = sb.kda_summary_bwd_sm90(in_b[0], in_b[1], in_b[3], in_b[4], in_b[5])
    torch.cuda.synchronize()
    assert torch.equal(Ha_s, Ha_1) and torch.equal(Ma_s, Ma_1)
    assert torch.equal(Ga_s, Ga_1) and torch.equal(MTa_s, MTa_1)
    assert torch.equal(Hb_s, Hb_ref) and torch.equal(Mb_s, Mb_ref)
    assert torch.equal(Gb_s, Gb_ref) and torch.equal(MTb_s, MTb_ref)

    # Multi-graph capture on the SAME stream with differing T_span (A=257, then B=1025, replay A after B)
    sg = torch.cuda.Stream()
    sg.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(sg):
        sf.kda_summary_fwd_sm90(in_a[1], in_a[2], in_a[3], in_a[4])
        sb.kda_summary_bwd_sm90(in_a[0], in_a[1], in_a[3], in_a[4], in_a[5])
        sf.kda_summary_fwd_sm90(in_b[1], in_b[2], in_b[3], in_b[4])
        sb.kda_summary_bwd_sm90(in_b[0], in_b[1], in_b[3], in_b[4], in_b[5])
    torch.cuda.current_stream().wait_stream(sg)

    g_a, g_b = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_a, stream=sg):
        Ha_g, Ma_g = sf.kda_summary_fwd_sm90(in_a[1], in_a[2], in_a[3], in_a[4])
        Ga_g, MTa_g = sb.kda_summary_bwd_sm90(in_a[0], in_a[1], in_a[3], in_a[4], in_a[5])
    with torch.cuda.graph(g_b, stream=sg):
        Hb_g, Mb_g = sf.kda_summary_fwd_sm90(in_b[1], in_b[2], in_b[3], in_b[4])
        Gb_g, MTb_g = sb.kda_summary_bwd_sm90(in_b[0], in_b[1], in_b[3], in_b[4], in_b[5])

    g_b.replay()
    g_a.replay()
    torch.cuda.synchronize()
    assert torch.equal(Ha_g, Ha_1) and torch.equal(Ma_g, Ma_1)
    assert torch.equal(Ga_g, Ga_1) and torch.equal(MTa_g, MTa_1)
    assert torch.equal(Hb_g, Hb_ref) and torch.equal(Mb_g, Mb_ref)
    assert torch.equal(Gb_g, Gb_ref) and torch.equal(MTb_g, MTb_ref)


@pytest.mark.sm90_only
@pytest.mark.cula_fast
@pytest.mark.parametrize("H", [4, 16, 32])
def test_sm90_kimi_cp_compose_affine_summaries_matches_ieee_fp32(ieee_fp32_matmul, H):
    """Fused persistent SM90 composer must match strict causal IEEE FP32 across R=0..63, Graph, and cache."""
    del ieee_fp32_matmul
    device = torch.device("cuda")
    D = 128

    def ref_compose(su: torch.Tensor, tr: torch.Tensor, reverse: bool) -> torch.Tensor:
        r_cnt = su.shape[0]
        if r_cnt == 0:
            return su.new_zeros((H, D, D))
        order = list(range(r_cnt - 1, -1, -1)) if reverse else list(range(r_cnt))
        acc = su[order[0]].clone()
        for idx in order[1:]:
            acc = torch.matmul(acc, tr[idx]) + su[idx]
        return acc

    for R in (0, 1, 2, 3, 7, 15, 63):
        torch.manual_seed(4200 + H * 31 + R)
        su = torch.randn(R, H, D, D, device=device, dtype=torch.float32) * 0.1
        tr = torch.randn(R, H, D, D, device=device, dtype=torch.float32) * 0.08
        for reverse in (False, True):
            got = sc.compose_affine_summaries_sm90(su, tr, reverse=reverse)
            ref = ref_compose(su, tr, reverse=reverse)
            assert got.dtype == torch.float32 and got.is_contiguous()
            assert torch.isfinite(got).all()
            if R > 0:
                assert _rel_err(got, ref) < 1e-5
            else:
                assert torch.equal(got, ref)
        if R == 2:
            cache_len = len(sc._COMPOSE_CACHE)
        elif R > 2:
            assert len(sc._COMPOSE_CACHE) == cache_len

    # CUDA Graph capture + bitwise determinism check at R=7
    torch.manual_seed(5555 + H)
    su_g = torch.randn(7, H, D, D, device=device, dtype=torch.float32) * 0.1
    tr_g = torch.randn(7, H, D, D, device=device, dtype=torch.float32) * 0.08
    eager_1 = sc.compose_affine_summaries_sm90(su_g, tr_g, reverse=False)
    eager_2 = sc.compose_affine_summaries_sm90(su_g, tr_g, reverse=False)
    assert torch.equal(eager_1, eager_2)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        sc.compose_affine_summaries_sm90(su_g, tr_g, reverse=False)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=s):
        captured = sc.compose_affine_summaries_sm90(su_g, tr_g, reverse=False)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, eager_1)


@pytest.mark.sm90_only
@pytest.mark.cula_fast
@pytest.mark.parametrize("S", [1, 2, 3, 4])
def test_sm90_kimi_cp_summaries_compute_transition_false_segments(ieee_fp32_matmul, S):
    """compute_transition=False must match full forward/backward state updates across all S."""
    del ieee_fp32_matmul
    device = torch.device("cuda")
    T, H, D = 2048 + 17 * S, 8, 128
    torch.manual_seed(8100 + S)
    q = torch.nn.functional.normalize(torch.randn(T, H, D, device=device), dim=-1).bfloat16()
    k = torch.nn.functional.normalize(torch.randn(T, H, D, device=device), dim=-1).bfloat16()
    v = torch.randn(T, H, D, device=device, dtype=torch.bfloat16) * 0.5
    dO = torch.randn(T, H, D, device=device, dtype=torch.bfloat16) * 0.5
    g = torch.full((T, H, D), -5e-4, device=device, dtype=torch.float32)
    beta = torch.full((T, H), 0.05, device=device, dtype=torch.float32)

    h_full, _ = sf.kda_summary_fwd_sm90(k, v, g, beta, num_segments=S, compute_transition=True)
    h_fast, m_none = sf.kda_summary_fwd_sm90(k, v, g, beta, num_segments=S, compute_transition=False)
    assert m_none is None
    assert _rel_err(h_fast, h_full) < 1e-3

    g_full, _ = sb.kda_summary_bwd_sm90(q, k, g, beta, dO, num_segments=S, compute_transition=True)
    g_fast, mt_none = sb.kda_summary_bwd_sm90(q, k, g, beta, dO, num_segments=S, compute_transition=False)
    assert mt_none is None
    assert _rel_err(g_fast, g_full) < 1e-3


@pytest.mark.sm90_only
@pytest.mark.cula_fast
def test_sm90_kimi_cp_summaries_multistrip_seed_parity(ieee_fp32_matmul):
    """Multi-strip init_h / init_g seeding (> max strip tokens) must match full composition under weak decay."""
    del ieee_fp32_matmul
    device = torch.device("cuda")
    T, H, D = 34000, 4, 128
    torch.manual_seed(9400)
    q = torch.nn.functional.normalize(torch.randn(T, H, D, device=device), dim=-1).bfloat16()
    k = torch.nn.functional.normalize(torch.randn(T, H, D, device=device), dim=-1).bfloat16()
    v = torch.randn(T, H, D, device=device, dtype=torch.bfloat16) * 0.5
    dO = torch.randn(T, H, D, device=device, dtype=torch.bfloat16) * 0.5
    g = torch.full((T, H, D), -1e-5, device=device, dtype=torch.float32)
    beta = torch.full((T, H), 1e-3, device=device, dtype=torch.float32)

    h_full, m_full = sf.kda_summary_fwd_sm90(k, v, g, beta, compute_transition=True)
    h_fast, m_none = sf.kda_summary_fwd_sm90(k, v, g, beta, compute_transition=False)
    assert m_none is None and m_full.norm().item() > 1.0
    assert _rel_err(h_fast, h_full) < 1e-3

    g_full, mt_full = sb.kda_summary_bwd_sm90(q, k, g, beta, dO, compute_transition=True)
    g_fast, mt_none = sb.kda_summary_bwd_sm90(q, k, g, beta, dO, compute_transition=False)
    assert mt_none is None and mt_full.norm().item() > 1.0
    assert _rel_err(g_fast, g_full) < 1e-3


@pytest.mark.sm90_only
@pytest.mark.cula_fast
@pytest.mark.parametrize("case", ["zero_g", "pos_g", "zero_beta"])
def test_sm90_kimi_cp_summaries_edge_gates_and_beta(ieee_fp32_matmul, case):
    """Edge cases: g=0.0, positive g=+0.01 (safe-path trigger), and beta=0.0 (pure decay)."""
    del ieee_fp32_matmul
    device = torch.device("cuda")
    T, H, D = 131, 4, 128
    torch.manual_seed(9500 + hash(case) % 100)
    q = torch.nn.functional.normalize(torch.randn(T, H, D, device=device), dim=-1).bfloat16()
    k = torch.nn.functional.normalize(torch.randn(T, H, D, device=device), dim=-1).bfloat16()
    v = torch.randn(T, H, D, device=device, dtype=torch.bfloat16) * 0.2
    dO = torch.randn(T, H, D, device=device, dtype=torch.bfloat16) * 0.2
    if case == "zero_g":
        g = torch.zeros((T, H, D), device=device, dtype=torch.float32)
        beta = torch.sigmoid(torch.randn(T, H, device=device)) * 0.5
    elif case == "pos_g":
        g = torch.full((T, H, D), 0.01, device=device, dtype=torch.float32)
        beta = torch.sigmoid(torch.randn(T, H, device=device)) * 0.5
    else:
        g = -(0.01 + 0.03 * torch.rand(T, H, D, device=device))
        beta = torch.zeros((T, H), device=device, dtype=torch.float32)

    H_out, M_out = sf.kda_summary_fwd_sm90(k, v, g, beta)
    H_ref, M_ref = _ref_summary_fwd(k, v, g, beta)
    assert torch.isfinite(H_out).all() and torch.isfinite(M_out).all()
    if case == "zero_beta":
        assert H_out.abs().max().item() == 0.0
    else:
        assert _rel_err(H_out, H_ref) < 1.5e-2
    assert _rel_err(M_out, M_ref) < 1.5e-2

    sc_val = D**-0.5
    G_out, MT_out = sb.kda_summary_bwd_sm90(q, k, g, beta, dO, scale=sc_val)
    G_ref, MT_ref = _ref_summary_bwd(q, k, g, beta, dO, scale=sc_val)
    assert torch.isfinite(G_out).all() and torch.isfinite(MT_out).all()
    assert _rel_err(G_out, G_ref) < 1.5e-2
    assert _rel_err(MT_out, MT_ref) < 1.5e-2
    assert _rel_err(MT_out, M_out.transpose(-1, -2)) < 1.5e-2


@pytest.mark.sm90_only
@pytest.mark.cula_fast
@pytest.mark.parametrize("H", [1, 19, 20, 64])
def test_sm90_kimi_cp_compose_head_boundaries_and_noncontig(ieee_fp32_matmul, H):
    """Cover adaptive BM=32/64 boundary (H=19 vs 20), H=1/64, and non-contiguous input views."""
    del ieee_fp32_matmul
    device = torch.device("cuda")
    R, D = 9, 128
    torch.manual_seed(9600 + H)
    su_full = torch.randn(2 * R, H, D, D, device=device, dtype=torch.float32) * 0.1
    tr_full = torch.randn(2 * R, H, D, D, device=device, dtype=torch.float32) * 0.08
    su = su_full[::2]
    tr = tr_full[::2].transpose(-1, -2)
    assert not su.is_contiguous() and not tr.is_contiguous()

    for reverse in (False, True):
        got = sc.compose_affine_summaries_sm90(su, tr, reverse=reverse)
        order = list(range(R - 1, -1, -1)) if reverse else list(range(R))
        acc = su[order[0]].contiguous().clone()
        for idx in order[1:]:
            acc = torch.matmul(acc, tr[idx].contiguous()) + su[idx].contiguous()
        assert torch.isfinite(got).all()
        assert _rel_err(got, acc) < 1e-5


@pytest.mark.sm90_only
@pytest.mark.cula_fast
def test_sm90_kimi_cp_summaries_multidevice_cache_and_arena_isolation(ieee_fp32_matmul):
    """Running summaries and composer on cuda:0 and cuda:1 must isolate compile caches and arenas."""
    del ieee_fp32_matmul
    if torch.cuda.device_count() < 2:
        pytest.skip("requires at least 2 CUDA devices")
    T, H, D = 193, 4, 128
    torch.manual_seed(9700)
    q0 = torch.nn.functional.normalize(torch.randn(T, H, D, device="cuda:0"), dim=-1).bfloat16()
    k0 = torch.nn.functional.normalize(torch.randn(T, H, D, device="cuda:0"), dim=-1).bfloat16()
    v0 = torch.randn(T, H, D, device="cuda:0", dtype=torch.bfloat16) * 0.2
    do0 = torch.randn(T, H, D, device="cuda:0", dtype=torch.bfloat16) * 0.2
    g0 = -(0.01 + 0.03 * torch.rand(T, H, D, device="cuda:0"))
    b0 = torch.sigmoid(torch.randn(T, H, device="cuda:0"))
    su0 = torch.randn(5, H, D, D, device="cuda:0", dtype=torch.float32) * 0.1
    tr0 = torch.randn(5, H, D, D, device="cuda:0", dtype=torch.float32) * 0.08

    H0, M0 = sf.kda_summary_fwd_sm90(k0, v0, g0, b0)
    G0, MT0 = sb.kda_summary_bwd_sm90(q0, k0, g0, b0, do0)
    C0 = sc.compose_affine_summaries_sm90(su0, tr0, reverse=False)

    q1, k1, v1, do1, g1, b1 = (t.to("cuda:1") for t in (q0, k0, v0, do0, g0, b0))
    su1, tr1 = su0.to("cuda:1"), tr0.to("cuda:1")
    H1, M1 = sf.kda_summary_fwd_sm90(k1, v1, g1, b1)
    G1, MT1 = sb.kda_summary_bwd_sm90(q1, k1, g1, b1, do1)
    C1 = sc.compose_affine_summaries_sm90(su1, tr1, reverse=False)

    assert H1.device == torch.device("cuda:1") and C1.device == torch.device("cuda:1")
    assert torch.equal(H0.cpu(), H1.cpu()) and torch.equal(M0.cpu(), M1.cpu())
    assert torch.equal(G0.cpu(), G1.cpu()) and torch.equal(MT0.cpu(), MT1.cpu())
    assert torch.equal(C0.cpu(), C1.cpu())


@pytest.mark.sm90_only
@pytest.mark.cula_fast
@pytest.mark.parametrize("gate_domain", ["log2", "log"])
def test_sm90_kimi_cp_summaries_large_reset_followed_by_small_decay(ieee_fp32_matmul, gate_domain):
    """Exact pairwise safe-path check: a large reset (-256) followed by a small decay (-1) must not clamp away."""
    del ieee_fp32_matmul
    device = torch.device("cuda")
    D = 128
    scale_g = 1.0 if gate_domain == "log2" else math.log(2.0)

    # Exact 3-token counterexample from review: k=e0, beta=0.5, v=[0, e0, 0], g_ch0=[0, -256, -1] (log2).
    k = torch.zeros((3, 1, D), device=device, dtype=torch.bfloat16)
    k[:, 0, 0] = 1.0
    q = k.clone()
    v = torch.zeros((3, 1, D), device=device, dtype=torch.bfloat16)
    v[1, 0, 0] = 1.0
    dO = torch.zeros((3, 1, D), device=device, dtype=torch.bfloat16)
    dO[2, 0, 0] = 1.0
    beta = torch.full((3, 1), 0.5, device=device, dtype=torch.float32)
    g = torch.zeros((3, 1, D), device=device, dtype=torch.float32)
    g[1, 0, 0] = -256.0 * scale_g
    g[2, 0, 0] = -1.0 * scale_g

    H_out, M_out = sf.kda_summary_fwd_sm90(k, v, g, beta, gate_domain=gate_domain)
    H_ref, M_ref = _ref_summary_fwd(k, v, g, beta, gate_domain=gate_domain)
    assert torch.isfinite(H_out).all() and torch.isfinite(M_out).all()
    assert abs(H_ref[0, 0, 0].item() - 0.125) < 1e-6
    assert abs(H_out[0, 0, 0].item() - H_ref[0, 0, 0].item()) < 1e-3
    assert _rel_err(H_out, H_ref) < 5e-3
    assert _rel_err(M_out, M_ref) < 5e-3

    G_out, MT_out = sb.kda_summary_bwd_sm90(q, k, g, beta, dO, scale=1.0, gate_domain=gate_domain)
    G_ref, MT_ref = _ref_summary_bwd(q, k, g, beta, dO, scale=1.0, gate_domain=gate_domain)
    assert torch.isfinite(G_out).all() and torch.isfinite(MT_out).all()
    assert _rel_err(G_out, G_ref) < 5e-3
    assert _rel_err(MT_out, MT_ref) < 5e-3

    # Multi-subblock (T=70) random sequence with large resets followed by small decays inside & across 16-token blocks.
    T2, H2 = 70, 2
    torch.manual_seed(9800 + (0 if gate_domain == "log2" else 1))
    q2 = torch.nn.functional.normalize(torch.randn(T2, H2, D, device=device), dim=-1).bfloat16()
    k2 = torch.nn.functional.normalize(torch.randn(T2, H2, D, device=device), dim=-1).bfloat16()
    v2 = torch.randn(T2, H2, D, device=device, dtype=torch.bfloat16) * 0.25
    dO2 = torch.randn(T2, H2, D, device=device, dtype=torch.bfloat16) * 0.25
    beta2 = torch.sigmoid(torch.randn(T2, H2, device=device)) * 0.5
    g2 = -(0.02 + 0.05 * torch.rand(T2, H2, D, device=device)) * scale_g
    # Inject large resets at tokens 5, 19, 47 followed by small decays.
    g2[5, :, :32] = -256.0 * scale_g
    g2[6, :, :32] = -1.0 * scale_g
    g2[19, :, 32:64] = -300.0 * scale_g
    g2[20, :, 32:64] = -0.5 * scale_g
    g2[47, :, 64:] = -240.0 * scale_g
    g2[48, :, 64:] = -0.25 * scale_g

    H2_out, M2_out = sf.kda_summary_fwd_sm90(k2, v2, g2, beta2, gate_domain=gate_domain)
    H2_ref, M2_ref = _ref_summary_fwd(k2, v2, g2, beta2, gate_domain=gate_domain)
    assert _rel_err(H2_out, H2_ref) < 1.5e-2
    assert _rel_err(M2_out, M2_ref) < 1.5e-2

    G2_out, MT2_out = sb.kda_summary_bwd_sm90(q2, k2, g2, beta2, dO2, scale=D**-0.5, gate_domain=gate_domain)
    G2_ref, MT2_ref = _ref_summary_bwd(q2, k2, g2, beta2, dO2, scale=D**-0.5, gate_domain=gate_domain)
    assert _rel_err(G2_out, G2_ref) < 1.5e-2
    assert _rel_err(MT2_out, MT2_ref) < 1.5e-2

    # CodeRabbit 0 * inf guard: orthogonal basis keys [e1, e0, e2] with extreme alternating gates
    # [-256, +256, -256] (and control [-64, +64, -64]) must stay finite and match FP64 oracle.
    for amp in (64.0, 256.0):
        k_alt = torch.zeros((3, 1, D), device=device, dtype=torch.bfloat16)
        k_alt[0, 0, 1] = 1.0
        k_alt[1, 0, 0] = 1.0
        k_alt[2, 0, 2] = 1.0
        q_alt = k_alt.clone()
        v_alt = torch.zeros((3, 1, D), device=device, dtype=torch.bfloat16)
        v_alt[0, 0, 0] = 0.5
        v_alt[1, 0, 1] = 0.5
        v_alt[2, 0, 2] = 0.5
        do_alt = v_alt.clone()
        b_alt = torch.full((3, 1), 0.5, device=device, dtype=torch.float32)
        g_alt = torch.zeros((3, 1, D), device=device, dtype=torch.float32)
        g_alt[0, 0, :] = -amp * scale_g
        g_alt[1, 0, :] = amp * scale_g
        g_alt[2, 0, :] = -amp * scale_g

        H_a, M_a = sf.kda_summary_fwd_sm90(k_alt, v_alt, g_alt, b_alt, gate_domain=gate_domain)
        H_ar, M_ar = _ref_summary_fwd(k_alt, v_alt, g_alt, b_alt, gate_domain=gate_domain)
        assert torch.isfinite(H_a).all() and torch.isfinite(M_a).all()
        assert _rel_err(H_a, H_ar) < 1e-2 and _rel_err(M_a, M_ar) < 1e-2

        G_a, MT_a = sb.kda_summary_bwd_sm90(q_alt, k_alt, g_alt, b_alt, do_alt, scale=1.0, gate_domain=gate_domain)
        G_ar, MT_ar = _ref_summary_bwd(q_alt, k_alt, g_alt, b_alt, do_alt, scale=1.0, gate_domain=gate_domain)
        assert torch.isfinite(G_a).all() and torch.isfinite(MT_a).all()
        assert _rel_err(G_a, G_ar) < 1e-2 and _rel_err(MT_a, MT_ar) < 1e-2


@pytest.mark.sm90_only
@pytest.mark.cula_fast
def test_sm90_kimi_cp_summaries_preserve_fp32_under_bf16_autocast(ieee_fp32_matmul):
    """Multi-segment, multi-strip, and rank composition must stay FP32 inside torch.autocast('cuda', bfloat16)."""
    del ieee_fp32_matmul
    from cula.distributed import kda as cp_kda

    device = torch.device("cuda")
    H, D = 4, 128
    torch.manual_seed(9900)

    # Exact review repro: T=1024, H=4, num_segments=2 (both compute_transition=True and False), plus unequal span T=128.
    for T, nseg in ((1024, 2), (128, 1)):
        q = torch.nn.functional.normalize(torch.randn(T, H, D, device=device), dim=-1).bfloat16()
        k = torch.nn.functional.normalize(torch.randn(T, H, D, device=device), dim=-1).bfloat16()
        v = torch.randn(T, H, D, device=device, dtype=torch.bfloat16) * 0.25
        dO = torch.randn(T, H, D, device=device, dtype=torch.bfloat16) * 0.25
        g = -(0.01 + 0.04 * torch.rand(T, H, D, device=device))
        beta = torch.sigmoid(torch.randn(T, H, device=device))

        for ct in (True, False):
            h_ref, m_ref = sf.kda_summary_fwd_sm90(k, v, g, beta, num_segments=nseg, compute_transition=ct)
            g_ref, mt_ref = sb.kda_summary_bwd_sm90(q, k, g, beta, dO, num_segments=nseg, compute_transition=ct)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h_ac, m_ac = sf.kda_summary_fwd_sm90(k, v, g, beta, num_segments=nseg, compute_transition=ct)
                g_ac, mt_ac = sb.kda_summary_bwd_sm90(q, k, g, beta, dO, num_segments=nseg, compute_transition=ct)
            assert h_ac.dtype == torch.float32 and g_ac.dtype == torch.float32
            assert torch.equal(h_ac, h_ref) and torch.equal(g_ac, g_ref)
            if ct:
                assert m_ac is not None and mt_ac is not None
                assert m_ac.dtype == torch.float32 and mt_ac.dtype == torch.float32
                assert torch.equal(m_ac, m_ref) and torch.equal(mt_ac, mt_ref)

    # Multi-strip (> _MAX_STRIP_TOKENS) under autocast.
    T_long, H_long = 34000, 2
    q_l = torch.nn.functional.normalize(torch.randn(T_long, H_long, D, device=device), dim=-1).bfloat16()
    k_l = torch.nn.functional.normalize(torch.randn(T_long, H_long, D, device=device), dim=-1).bfloat16()
    v_l = torch.randn(T_long, H_long, D, device=device, dtype=torch.bfloat16) * 0.2
    do_l = torch.randn(T_long, H_long, D, device=device, dtype=torch.bfloat16) * 0.2
    g_l = torch.full((T_long, H_long, D), -1e-4, device=device, dtype=torch.float32)
    b_l = torch.full((T_long, H_long), 1e-2, device=device, dtype=torch.float32)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hl, ml = sf.kda_summary_fwd_sm90(k_l, v_l, g_l, b_l, compute_transition=True)
        gl, mtl = sb.kda_summary_bwd_sm90(q_l, k_l, g_l, b_l, do_l, compute_transition=True)
    assert hl.dtype == ml.dtype == gl.dtype == mtl.dtype == torch.float32

    # Rank composition fallback & SM90 kernel under autocast.
    su = torch.randn(3, H, D, D, device=device, dtype=torch.float32) * 0.1
    tr = torch.randn(3, H, D, D, device=device, dtype=torch.float32) * 0.08
    for use_sm90 in (False, True):
        c_ref = cp_kda._compose_affine_summaries(su, tr, reverse=False, use_sm90_kernel=use_sm90)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            c_ac = cp_kda._compose_affine_summaries(su, tr, reverse=False, use_sm90_kernel=use_sm90)
        assert c_ac.dtype == torch.float32
        assert torch.equal(c_ac, c_ref)


@pytest.mark.sm90_only
@pytest.mark.cula_fast
def test_sm90_compose_affine_pair_all_bm_regimes(ieee_fp32_matmul):
    """Verify compose_affine_summaries_sm90 and compose_affine_pair_sm90 across BM=16/32/64 and R=0/1/16."""
    del ieee_fp32_matmul
    from cula.ops.kda.sm90.cp.compose import compose_affine_pair_sm90, compose_affine_summaries_sm90

    device = torch.device("cuda")
    D = 128
    torch.manual_seed(9910)

    # R=0 and R=1 edge cases (R=1 must return fresh clones without aliasing input).
    su1 = torch.randn(1, 4, D, D, device=device, dtype=torch.float32)
    tr1 = torch.randn(1, 4, D, D, device=device, dtype=torch.float32)
    out1 = compose_affine_summaries_sm90(su1, tr1, reverse=False)
    assert torch.equal(out1, su1[0]) and out1.data_ptr() != su1.data_ptr()
    out1_h, out1_m = compose_affine_pair_sm90(su1, tr1, reverse=True)
    assert torch.equal(out1_h, su1[0]) and out1_h.data_ptr() != su1.data_ptr()
    assert torch.equal(out1_m, tr1[0]) and out1_m.data_ptr() != tr1.data_ptr()
    out0 = compose_affine_summaries_sm90(su1[:0], tr1[:0], reverse=False)
    assert out0.shape == (4, D, D) and torch.count_nonzero(out0) == 0

    for H in (4, 8, 16, 32):
        R = 9 if H == 4 else 5
        su = torch.randn(R, H, D, D, device=device, dtype=torch.float32) * 0.03
        tr = (
            torch.eye(D, device=device, dtype=torch.float32) * 0.98 + torch.randn(R, H, D, D, device=device) * 0.005
        ).contiguous()
        for reverse in (False, True):
            idxs = range(R - 1, -1, -1) if reverse else range(R)
            s_ref = su[idxs[0]].clone()
            m_ref = tr[idxs[0]].clone()
            for idx in idxs[1:]:
                s_ref = torch.matmul(s_ref, tr[idx]) + su[idx]
                m_ref = torch.matmul(m_ref, tr[idx])
            s_single = compose_affine_summaries_sm90(su, tr, reverse=reverse)
            s_pair, m_pair = compose_affine_pair_sm90(su, tr, reverse=reverse)
            assert (s_single - s_ref).abs().max().item() < 1e-5
            assert (s_pair - s_ref).abs().max().item() < 1e-5
            assert (m_pair - m_ref).abs().max().item() < 1e-5


@pytest.mark.sm90_only
@pytest.mark.cula_fast
def test_sm90_kimi_cp_summaries_dual_stream_cuda_graph(ieee_fp32_matmul):
    """Dual-stream concurrent scans and asymmetric wave-packing must capture and replay bit-identically in CUDA Graphs."""
    del ieee_fp32_matmul
    device = torch.device("cuda")
    D = 128
    torch.manual_seed(9920)

    for H, T in ((4, 4096), (32, 16384)):
        q = torch.nn.functional.normalize(torch.randn(T, H, D, device=device), dim=-1).bfloat16()
        k = torch.nn.functional.normalize(torch.randn(T, H, D, device=device), dim=-1).bfloat16()
        v = torch.randn(T, H, D, device=device, dtype=torch.bfloat16) * 0.25
        do = torch.randn(T, H, D, device=device, dtype=torch.bfloat16) * 0.25
        g = -(0.01 + 0.04 * torch.rand(T, H, D, device=device))
        beta = torch.sigmoid(torch.randn(T, H, device=device))

        for ct in (True, False):
            hf_ref, mf_ref = sf.kda_summary_fwd_sm90(k, v, g, beta, compute_transition=ct)
            gb_ref, mt_ref = sb.kda_summary_bwd_sm90(q, k, g, beta, do, compute_transition=ct)
            torch.cuda.synchronize()

            cap_stream = torch.cuda.Stream(device=device)
            cap_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(cap_stream):
                sf.kda_summary_fwd_sm90(k, v, g, beta, compute_transition=ct)
                sb.kda_summary_bwd_sm90(q, k, g, beta, do, compute_transition=ct)
            torch.cuda.current_stream(device).wait_stream(cap_stream)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=cap_stream):
                hf_g, mf_g = sf.kda_summary_fwd_sm90(k, v, g, beta, compute_transition=ct)
                gb_g, mt_g = sb.kda_summary_bwd_sm90(q, k, g, beta, do, compute_transition=ct)
            hf_g.zero_()
            gb_g.zero_()
            if mf_g is not None:
                mf_g.zero_()
            if mt_g is not None:
                mt_g.zero_()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(hf_g, hf_ref)
            assert torch.equal(gb_g, gb_ref)
            if ct:
                assert mf_g is not None and mt_g is not None
                assert torch.equal(mf_g, mf_ref)
                assert torch.equal(mt_g, mt_ref)
