# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""SM80 KDA bwd_wy_dqkg tests against a pure-torch chunk reference."""

from __future__ import annotations

import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from cula.kda import chunk_bwd
from cula.ops.kda.index import prepare_chunk_indices
from cula.ops.kda.sm80.bwd_wy_dqkg import BT, _check_state_extent, chunk_kda_bwd_wy_dqkg_fused

pytestmark = [
    pytest.mark.kda_fast,
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 8,
        reason="SM80-family CUDA device required",
    ),
]

D = 128


def _ref_bwd(q, k, v, v_new, g, beta, A, h, do, dh, dv, scale=None, cu_seqlens=None):
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[3]
    if scale is None:
        scale = K**-0.5
    dev = q.device
    if cu_seqlens is None:
        cu = [b * T for b in range(B + 1)]
    else:
        cu = cu_seqlens.tolist()
    qf = q.reshape(-1, H, K)
    kf = k.reshape(-1, H, K)
    vf = v.reshape(-1, HV, V)
    vnf = v_new.reshape(-1, HV, V)
    gf = g.reshape(-1, HV, K)
    betaf = beta.reshape(-1, HV)
    Af = A.reshape(-1, HV, BT)
    hf = h.reshape(-1, HV, K, V)
    dhf = dh.reshape(-1, HV, K, V)
    dof = do.reshape(-1, HV, V)
    dvf = dv.reshape(-1, HV, V)
    dq = torch.zeros(B * T, HV, K, dtype=torch.float32, device=dev)
    dk = torch.zeros_like(dq)
    dv2 = torch.zeros(B * T, HV, V, dtype=torch.bfloat16, device=dev)
    db = torch.zeros(B * T, HV, dtype=torch.float32, device=dev)
    dg = torch.zeros_like(dq)
    dA = torch.zeros(B * T, HV, BT, dtype=torch.float32, device=dev)
    lower = torch.tril(torch.ones(BT, BT, dtype=torch.bool, device=dev), -1)
    chunk_idx = 0
    for b in range(len(cu) - 1):
        bos, eos = int(cu[b]), int(cu[b + 1])
        L = eos - bos
        nt = (L + BT - 1) // BT
        for tile in range(nt):
            rb = bos + tile * BT
            valid = min(BT, eos - rb)
            for hv in range(HV):
                qk = hv // (HV // H)
                A_blk = torch.zeros(BT, BT, dtype=torch.bfloat16, device=dev)
                A_blk[:valid, :] = Af[rb : rb + valid, hv, :]
                v_blk = torch.zeros(BT, V, dtype=torch.bfloat16, device=dev)
                v_blk[:valid, :] = vf[rb : rb + valid, hv, :]
                dv_blk = torch.zeros(BT, V, dtype=torch.bfloat16, device=dev)
                dv_blk[:valid, :] = dvf[rb : rb + valid, hv, :]
                beta_blk = torch.zeros(BT, dtype=torch.float32, device=dev)
                beta_blk[:valid] = betaf[rb : rb + valid, hv].float()
                do_blk = torch.zeros(BT, V, dtype=torch.bfloat16, device=dev)
                do_blk[:valid, :] = dof[rb : rb + valid, hv, :]
                vnew_blk = torch.zeros(BT, V, dtype=torch.bfloat16, device=dev)
                vnew_blk[:valid, :] = vnf[rb : rb + valid, hv, :]
                dv2_raw = A_blk.T.float() @ dv_blk.float()
                dv2_blk = (dv2_raw * beta_blk[:, None]).to(torch.bfloat16)
                dv2[rb : rb + valid, hv, :] = dv2_blk[:valid]
                db_blk = (dv2_raw * v_blk.float()).sum(dim=1)
                dA_raw = dv_blk.float() @ v_blk.float().T
                valid_mask = torch.zeros(BT, dtype=torch.bool, device=dev)
                valid_mask[:valid] = True
                m_last = torch.zeros(BT, 1, dtype=torch.float32, device=dev)
                m_last[valid - 1, 0] = 1.0
                for kt in range(K // 64):
                    ks = kt * 64
                    q_blk = torch.zeros(BT, 64, dtype=torch.bfloat16, device=dev)
                    q_blk[:valid, :] = qf[rb : rb + valid, qk, ks : ks + 64]
                    k_blk = torch.zeros(BT, 64, dtype=torch.bfloat16, device=dev)
                    k_blk[:valid, :] = kf[rb : rb + valid, qk, ks : ks + 64]
                    g_blk = torch.zeros(BT, 64, dtype=torch.float32, device=dev)
                    g_blk[:valid, :] = gf[rb : rb + valid, hv, ks : ks + 64]
                    ht = hf[chunk_idx, hv, ks : ks + 64, :]
                    dht = dhf[chunk_idx, hv, ks : ks + 64, :]
                    dq_blk = do_blk.float() @ ht.float().T
                    dk_inter = vnew_blk.float() @ dht.float().T
                    dw_blk = -(dv_blk.float() @ ht.float().T).to(torch.bfloat16)
                    dgk = (ht.float() * dht.float()).sum(dim=1)
                    gn = g_blk[valid - 1, :]
                    exp_g = torch.exp2(g_blk)
                    dq_blk = dq_blk * exp_g * scale
                    dk_pre = dk_inter * torch.where(
                        valid_mask[:, None], torch.exp2(gn[None, :] - g_blk), torch.zeros_like(g_blk)
                    )
                    kg = k_blk.float() * exp_g
                    dA_raw += dw_blk.float() @ kg.to(torch.bfloat16).float().T
                    dkgb = A_blk.T.float() @ dw_blk.float()
                    db_k = (dkgb * kg).sum(dim=1)
                    kdk = k_blk.float() * dk_pre
                    dgk = torch.exp2(gn) * dgk + kdk.sum(dim=0)
                    dg_blk = q_blk.float() * dq_blk - kdk + m_last * dgk[None, :] + kg * dkgb * beta_blk[:, None]
                    dk_blk = dk_pre + dkgb * (exp_g * beta_blk[:, None])
                    db_blk += db_k
                    dq[rb : rb + valid, hv, ks : ks + 64] = dq_blk[:valid]
                    dk[rb : rb + valid, hv, ks : ks + 64] = dk_blk[:valid]
                    dg[rb : rb + valid, hv, ks : ks + 64] = dg_blk[:valid]
                valid2 = torch.zeros(BT, BT, dtype=torch.bool, device=dev)
                valid2[:valid, :valid] = True
                m = torch.where(lower & valid2, dA_raw * beta_blk[None, :], torch.zeros_like(dA_raw))
                temp = m.to(torch.bfloat16).float() @ A_blk.T.float()
                dAf = A_blk.T.float() @ temp.to(torch.bfloat16).float()
                dAf = torch.where(lower & valid2, -dAf, torch.zeros_like(dAf))
                dA[rb : rb + valid, hv, :] = dAf[:valid]
                db[rb : rb + valid, hv] = db_blk[:valid]
            chunk_idx += 1
    return (
        dq.reshape(B, T, HV, K),
        dk.reshape(B, T, HV, K),
        dv2.reshape(B, T, HV, V),
        db.reshape(B, T, HV),
        dg.reshape(B, T, HV, K),
        dA.reshape(B, T, HV, BT),
    )


def _inputs(B, T, H, HV, beta_dtype=torch.float32, cu_seqlens=None, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    d = torch.bfloat16
    T_total = B * T
    if cu_seqlens is not None:
        B = 1
        T_total = int(cu_seqlens[-1].item())
        T = T_total
    q = torch.randn(B, T, H, D, dtype=d, device="cuda", generator=gen) * 0.2
    k = torch.randn(B, T, H, D, dtype=d, device="cuda", generator=gen) * 0.2
    v = torch.randn(B, T, HV, D, dtype=d, device="cuda", generator=gen) * 0.2
    v_new = torch.randn(B, T, HV, D, dtype=d, device="cuda", generator=gen) * 0.2
    g = -torch.rand(B, T, HV, D, dtype=torch.float32, device="cuda", generator=gen) * 0.5
    beta = torch.rand(B, T, HV, dtype=beta_dtype, device="cuda", generator=gen) * 0.5
    A = torch.randn(B, T, HV, BT, dtype=d, device="cuda", generator=gen) * 0.1
    if cu_seqlens is None:
        nt = B * ((T + BT - 1) // BT)
        ci = None
    else:
        ci = prepare_chunk_indices(cu_seqlens, BT)
        nt = int(ci.shape[0])
    h = (
        torch.randn(
            B if cu_seqlens is None else 1,
            nt // B if cu_seqlens is None else nt,
            HV,
            D,
            D,
            dtype=d,
            device="cuda",
            generator=gen,
        )
        * 0.1
    )
    do = torch.randn(B, T, HV, D, dtype=d, device="cuda", generator=gen) * 0.2
    dh = torch.randn_like(h) * 0.1
    dv = torch.randn(B, T, HV, D, dtype=d, device="cuda", generator=gen) * 0.2
    return dict(q=q, k=k, v=v, v_new=v_new, g=g, beta=beta, A=A, h=h, do=do, dh=dh, dv=dv), cu_seqlens, ci


def _check(out, ref, tol=2e-3):
    names = ("dq", "dk", "dv2", "db", "dg", "dA")
    for name, actual, expected in zip(names, out, ref):
        assert actual.shape == expected.shape, f"{name}: {actual.shape} vs {expected.shape}"
        assert torch.isfinite(actual.float()).all(), f"{name} has non-finite values"
        rel = (actual.float() - expected.float()).norm().item() / (expected.float().norm().item() + 1e-8)
        assert rel < tol, f"{name} relative L2 error {rel:.5e} >= {tol}"


@pytest.mark.parametrize(
    "B,T,H,HV,beta_dtype",
    [
        (1, 64, 2, 2, torch.float32),
        (1, 64, 2, 2, torch.bfloat16),
        (2, 128, 2, 4, torch.float32),
        (2, 128, 2, 4, torch.bfloat16),
        (1, 192, 4, 4, torch.float32),
    ],
)
def test_sm80_bwd_wy_dqkg_fixed(B, T, H, HV, beta_dtype):
    inputs, _, _ = _inputs(B, T, H, HV, beta_dtype=beta_dtype, seed=B * 7 + T + H)
    before = {name: tensor.clone() for name, tensor in inputs.items()}
    out = chunk_kda_bwd_wy_dqkg_fused(**inputs, scale=D**-0.5)
    ref = _ref_bwd(**inputs, scale=D**-0.5)
    _check(out, ref)
    for name, tensor in inputs.items():
        assert torch.equal(tensor, before[name]), f"{name} was modified"


@pytest.mark.parametrize(
    "cu",
    [
        [0, 48, 112, 128],
        [0, 73, 200],
        [0, 1, 65, 129, 192],
        [0, 0, 64],
        [0, 48, 48, 128],
    ],
)
def test_sm80_bwd_wy_dqkg_varlen_ragged(cu):
    cu_t = torch.tensor(cu, dtype=torch.int32, device="cuda")
    T = cu[-1]
    inputs, _, ci = _inputs(1, T, 2, 4, cu_seqlens=cu_t, seed=cu[-1] + len(cu))
    out = chunk_kda_bwd_wy_dqkg_fused(**inputs, scale=D**-0.5, cu_seqlens=cu_t, chunk_indices=ci)
    ref = _ref_bwd(**inputs, scale=D**-0.5, cu_seqlens=cu_t)
    _check(out, ref)
    # No NaNs and full packed extent covered.
    for tensor in out:
        assert torch.isfinite(tensor.float()).all()


def test_sm80_bwd_wy_dqkg_dispatch():
    inputs, _, _ = _inputs(1, 64, 2, 2, seed=99)
    assert chunk_bwd._select_chunk_kda_bwd_wy_dqkg_fused(inputs["q"], inputs["v"]) is chunk_kda_bwd_wy_dqkg_fused
    assert chunk_bwd._select_chunk_kda_bwd_wy_dqkg_fused(inputs["q"], inputs["v"])(**inputs) is not None


@pytest.mark.parametrize(
    ("total_nt", "value_heads", "ok"),
    [(2047, 64, True), (2048, 64, False), (131071, 1, True), (131072, 1, False)],
)
def test_sm80_bwd_wy_dqkg_state_extent_boundary(total_nt, value_heads, ok):
    if ok:
        _check_state_extent(total_nt, value_heads, D, D)
    else:
        with pytest.raises(ValueError, match="h/dH state elements"):
            _check_state_extent(total_nt, value_heads, D, D)


def test_sm80_bwd_wy_dqkg_rejects_oversized_state_extent_without_launch():
    # 2049 one-token chunks at HV=64 reaches the signed 32-bit h/dH element offset limit.
    B, T, H, HV = 1, 1, 1, 64
    q = torch.zeros(B, T, H, D, dtype=torch.bfloat16, device="cuda")
    v = torch.zeros(B, T, HV, D, dtype=torch.bfloat16, device="cuda")
    g = torch.zeros(B, T, HV, D, dtype=torch.float32, device="cuda")
    beta = torch.zeros(B, T, HV, dtype=torch.float32, device="cuda")
    A = torch.zeros(B, T, HV, BT, dtype=torch.bfloat16, device="cuda")
    cu = torch.tensor([0, T], dtype=torch.int32, device="cuda")
    ci = torch.zeros(2049, 2, dtype=torch.int32, device="cuda")
    empty = torch.empty(0, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="h/dH state elements"):
        chunk_kda_bwd_wy_dqkg_fused(
            q=q,
            k=q,
            v=v,
            v_new=v,
            g=g,
            beta=beta,
            A=A,
            h=empty,
            do=v,
            dh=empty,
            dv=v,
            cu_seqlens=cu,
            chunk_indices=ci,
        )


def test_sm80_bwd_wy_dqkg_rejects_bad_inputs():
    inputs, _, _ = _inputs(1, 64, 2, 2, seed=5)
    with pytest.raises(ValueError, match="chunk_size=64"):
        chunk_kda_bwd_wy_dqkg_fused(**inputs, chunk_size=32)
    bad = dict(inputs)
    bad["v"] = torch.empty(1, 64, 3, D, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="divisible by H"):
        chunk_kda_bwd_wy_dqkg_fused(**bad)
    bad = dict(inputs)
    bad["g"] = inputs["g"].to(torch.bfloat16)
    with pytest.raises(ValueError, match="g must have dtype"):
        chunk_kda_bwd_wy_dqkg_fused(**bad)
    bad = dict(inputs)
    bad["beta"] = inputs["beta"].to(torch.float16)
    with pytest.raises(ValueError, match="beta must be float32 or bfloat16"):
        chunk_kda_bwd_wy_dqkg_fused(**bad)
    bad = dict(inputs)
    bad["q"] = inputs["q"].transpose(1, 2).contiguous().transpose(1, 2)
    with pytest.raises(ValueError, match="contiguous"):
        chunk_kda_bwd_wy_dqkg_fused(**bad)
    bad = dict(inputs)
    bad["h"] = inputs["h"][:, :0]
    with pytest.raises(ValueError, match="B\\*NT"):
        chunk_kda_bwd_wy_dqkg_fused(**bad)
    base = torch.empty(inputs["q"].numel() + 1, dtype=torch.bfloat16, device="cuda")
    bad = dict(inputs)
    bad["q"] = base[1:].view_as(inputs["q"])
    with pytest.raises(ValueError, match="16-byte aligned"):
        chunk_kda_bwd_wy_dqkg_fused(**bad)
    bad = dict(inputs)
    bad["cu_seqlens"] = torch.tensor([0], dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="cu_seqlens"):
        chunk_kda_bwd_wy_dqkg_fused(**bad)
    bad = dict(inputs)
    bad["chunk_indices"] = torch.zeros(1, 3, dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="chunk_indices"):
        chunk_kda_bwd_wy_dqkg_fused(**bad)
    bad = dict(inputs)
    bad["chunk_indices"] = torch.empty(0, 2, dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="at least one chunk"):
        chunk_kda_bwd_wy_dqkg_fused(**bad)


def test_sm80_bwd_wy_dqkg_rejects_bad_chunk_maps():
    inputs, _, _ = _inputs(1, 64, 2, 2, seed=11)
    bad = dict(inputs)
    bad["chunk_indices"] = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="tile ids"):
        chunk_kda_bwd_wy_dqkg_fused(**bad)
    for bad_ci, match in [
        ([[1, 0]], "batch ids"),
        ([[-1, 0]], "batch ids"),
        ([[0, -1]], "tile ids"),
    ]:
        bad = dict(inputs)
        bad["chunk_indices"] = torch.tensor(bad_ci, dtype=torch.int32, device="cuda")
        with pytest.raises(ValueError, match=match):
            chunk_kda_bwd_wy_dqkg_fused(**bad)

    inputs128, _, _ = _inputs(1, 128, 2, 2, seed=12)
    bad = dict(inputs128)
    bad["chunk_indices"] = torch.tensor([[0, 0], [0, 0]], dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="duplicate"):
        chunk_kda_bwd_wy_dqkg_fused(**bad)
    bad = dict(inputs128)
    bad["chunk_indices"] = torch.tensor([[0, 1], [0, 0]], dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="canonical"):
        chunk_kda_bwd_wy_dqkg_fused(**bad)
    bad = dict(inputs128)
    bad["chunk_indices"] = torch.tensor([[0, 0]], dtype=torch.int32, device="cuda")
    bad["h"] = inputs128["h"][:, :1]
    bad["dh"] = inputs128["dh"][:, :1]
    with pytest.raises(ValueError, match="cover every sequence chunk"):
        chunk_kda_bwd_wy_dqkg_fused(**bad)
    bad = dict(inputs)
    bad["chunk_indices"] = torch.tensor([[0, 0], [0, 0]], dtype=torch.int32, device="cuda")
    bad["h"] = torch.cat((inputs["h"], inputs["h"]), dim=1)
    bad["dh"] = torch.cat((inputs["dh"], inputs["dh"]), dim=1)
    with pytest.raises(ValueError, match="cover every sequence chunk"):
        chunk_kda_bwd_wy_dqkg_fused(**bad)

    for cu_vals, match in [
        ([1, 64], "must start at 0"),
        ([0, 32], "T_total=64"),
        ([0, 80, 64], "non-decreasing"),
        ([0, -1, 64], "non-decreasing"),
    ]:
        bad = dict(inputs)
        bad["cu_seqlens"] = torch.tensor(cu_vals, dtype=torch.int32, device="cuda")
        bad["chunk_indices"] = torch.tensor([[0, 0]], dtype=torch.int32, device="cuda")
        with pytest.raises(ValueError, match=match):
            chunk_kda_bwd_wy_dqkg_fused(**bad)
        bad = dict(inputs)
        bad["cu_seqlens"] = torch.tensor(cu_vals, dtype=torch.int32, device="cuda")
        with pytest.raises(ValueError, match=match):
            chunk_kda_bwd_wy_dqkg_fused(**bad)


def test_sm80_bwd_wy_dqkg_rejects_cuda_graph_capture():
    inputs, _, _ = _inputs(1, 64, 2, 2, seed=13)
    chunk_kda_bwd_wy_dqkg_fused(**inputs)
    graph = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="CUDA graph capture"), torch.cuda.graph(graph):
        chunk_kda_bwd_wy_dqkg_fused(**inputs)


def test_sm80_bwd_wy_dqkg_revalidates_mutated_chunk_map():
    inputs, _, _ = _inputs(1, 64, 2, 2, seed=14)
    inputs["cu_seqlens"] = torch.tensor([0, 64], dtype=torch.int32, device="cuda")
    inputs["chunk_indices"] = torch.tensor([[0, 0]], dtype=torch.int32, device="cuda")
    chunk_kda_bwd_wy_dqkg_fused(**inputs)
    inputs["chunk_indices"][0, 0] = 1
    with pytest.raises(ValueError, match="batch ids"):
        chunk_kda_bwd_wy_dqkg_fused(**inputs)
    inputs["chunk_indices"][0, 0] = 0
    chunk_kda_bwd_wy_dqkg_fused(**inputs)
    # `.data` mutation does not bump _version; validation must not rely on a stale cache.
    inputs["chunk_indices"].data[0, 0] = 1
    with pytest.raises(ValueError, match="batch ids"):
        chunk_kda_bwd_wy_dqkg_fused(**inputs)


def test_sm80_bwd_wy_dqkg_mutated_public_cached_metadata_does_not_affect_generated_map():
    from cula.ops.kda.index import prepare_chunk_indices
    from cula.utils import prepare_uniform_cu_seqlens

    inputs, _, _ = _inputs(1, 128, 2, 2, seed=16)
    clean = chunk_kda_bwd_wy_dqkg_fused(**inputs)
    dev = inputs["q"].device
    cu = prepare_uniform_cu_seqlens(1, 128, dev, torch.int32)
    ci = prepare_chunk_indices(cu, 64)
    cu_clean, ci_clean = cu.clone(), ci.clone()
    try:
        cu[1] = 999
        ci[1].copy_(ci[0])
        got = chunk_kda_bwd_wy_dqkg_fused(**inputs)
        for got_tensor, clean_tensor in zip(got, clean, strict=True):
            torch.testing.assert_close(got_tensor, clean_tensor, atol=0.0, rtol=0.0)
    finally:
        ci.copy_(ci_clean)
        cu.copy_(cu_clean)


def test_sm80_bwd_wy_dqkg_cu_only_generated_map_ignores_public_chunk_cache():
    from cula.ops.kda.index import prepare_chunk_indices

    cu = torch.tensor([0, 64, 128], dtype=torch.int32, device="cuda")
    inputs, _, _ = _inputs(1, 128, 1, 1, cu_seqlens=cu, seed=23)
    clean = chunk_kda_bwd_wy_dqkg_fused(**inputs, scale=1.0, cu_seqlens=cu)
    ci = prepare_chunk_indices(cu, 64)
    ci_clean = ci.clone()
    try:
        ci.copy_(ci.flip(0))
        got = chunk_kda_bwd_wy_dqkg_fused(**inputs, scale=1.0, cu_seqlens=cu)
        for got_tensor, clean_tensor in zip(got, clean, strict=True):
            torch.testing.assert_close(got_tensor, clean_tensor, atol=0.0, rtol=0.0)
    finally:
        ci.copy_(ci_clean)


def test_sm80_bwd_wy_dqkg_cu_only_ragged_partial_chunks():
    cu = torch.tensor([0, 65, 66, 196], dtype=torch.int32, device="cuda")
    inputs, _, _ = _inputs(1, 196, 2, 2, cu_seqlens=cu, seed=24)
    out = chunk_kda_bwd_wy_dqkg_fused(**inputs, scale=D**-0.5, cu_seqlens=cu)
    ref = _ref_bwd(**inputs, scale=D**-0.5, cu_seqlens=cu)
    _check(out, ref)


def test_sm80_bwd_wy_dqkg_accepts_inference_chunk_metadata():
    inputs, _, _ = _inputs(1, 64, 2, 2, seed=17)
    clean = chunk_kda_bwd_wy_dqkg_fused(**inputs)
    with torch.inference_mode():
        cu = torch.tensor([0, 64], dtype=torch.int32, device="cuda")
        ci = torch.tensor([[0, 0]], dtype=torch.int32, device="cuda")
    assert cu.is_inference() and ci.is_inference()
    got = chunk_kda_bwd_wy_dqkg_fused(**inputs, cu_seqlens=cu, chunk_indices=ci)
    for got_tensor, clean_tensor in zip(got, clean, strict=True):
        torch.testing.assert_close(got_tensor, clean_tensor, atol=0.0, rtol=0.0)


def test_sm80_bwd_wy_dqkg_validation_ignores_cuda_default_device():
    inputs, _, _ = _inputs(1, 64, 2, 2, seed=18)
    cu = torch.tensor([0, 64], dtype=torch.int32, device="cuda")
    ci = torch.tensor([[0, 0]], dtype=torch.int32, device="cuda")
    old = torch.get_default_device()
    try:
        torch.set_default_device("cuda")
        chunk_kda_bwd_wy_dqkg_fused(**inputs, cu_seqlens=cu, chunk_indices=ci)
    finally:
        torch.set_default_device(old)
