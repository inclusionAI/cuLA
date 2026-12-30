# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""SM80 KDA GVA prefill tests against a pure-torch token recurrence.

GVA (grouped-value attention): q/k have H heads, v/g/beta/out have HV heads
(HV >= H, HV % H == 0). Value head ``hv`` uses qk head ``hv // (HV // H)``;
gate, beta, state and output are per value head.
"""

from __future__ import annotations

import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from cula.kda import kda_prefill

pytestmark = [
    pytest.mark.kda_fast,
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 8,
        reason="SM80-family CUDA device required",
    ),
]

D = 128


def torch_kda_prefill_gva_ref(
    q,  # (B, T, H, D) bf16
    k,  # (B, T, H, D) bf16
    v,  # (B, T, HV, D) bf16
    g,  # (B, T, HV, D) bf16, log-space gate input
    beta,  # (B, T, HV) bf16, pre-sigmoid logits
    A_log,  # (HV,) fp32
    dt_bias,  # (HV, D) fp32
    initial_state=None,  # (N, HV, V, K) fp32 VK layout
    scale=None,
    lower_bound=-5.0,
    cu_seqlens=None,  # (N+1,) int32
):
    """Returns (o: (B, T, HV, V) fp32, ht: (N, HV, V, K) fp32)."""
    B, T, H, head_dim = q.shape
    HV = v.shape[2]
    if scale is None:
        scale = head_dim**-0.5
    A = torch.exp(A_log.float())
    if cu_seqlens is None:
        seqs = [(b, 0, T) for b in range(B)]
        n_seqs = B
    else:
        cu = cu_seqlens.tolist()
        seqs = [(0, cu[i], cu[i + 1]) for i in range(len(cu) - 1)]
        n_seqs = len(seqs)

    if initial_state is None:
        ht = torch.zeros(n_seqs, HV, head_dim, head_dim, dtype=torch.float32, device=q.device)
    else:
        ht = initial_state.float().clone()
    o = torch.zeros(B, T, HV, head_dim, dtype=torch.float32, device=q.device)

    for n, (b, start, end) in enumerate(seqs):
        for t in range(start, end):
            for hv in range(HV):
                qh = hv // (HV // H)
                qv = q[b, t, qh].float()
                kv = k[b, t, qh].float()
                qn = qv * torch.rsqrt((qv * qv).sum() + 1e-6) * scale
                kn = kv * torch.rsqrt((kv * kv).sum() + 1e-6)

                x = A[hv] * (g[b, t, hv].float() + dt_bias[hv].float())
                decay = torch.exp(lower_bound * torch.sigmoid(x))

                state = decay[None, :] * ht[n, hv]
                v_new = torch.sigmoid(beta[b, t, hv].float()) * (v[b, t, hv].float() - state @ kn)
                state = state + v_new[:, None] * kn[None, :]
                ht[n, hv] = state
                o[b, t, hv] = state @ qn

    return o, ht


def _make_gva_inputs(B, T, H, HV, *, with_state, n_state=None, seed=42):
    torch.manual_seed(seed)
    dev = "cuda"
    q = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=dev)
    k = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=dev)
    v = torch.randn(B, T, HV, D, dtype=torch.bfloat16, device=dev)
    g = torch.randn(B, T, HV, D, dtype=torch.bfloat16, device=dev)
    A_log = torch.randn(HV, dtype=torch.float32, device=dev) * 0.5
    dt_bias = torch.randn(HV, D, dtype=torch.float32, device=dev) * 0.1
    beta = torch.randn(B, T, HV, dtype=torch.bfloat16, device=dev)
    n_state = B if n_state is None else n_state
    h0 = torch.randn(n_state, HV, D, D, dtype=torch.float32, device=dev) * 0.1 if with_state else None
    return q, k, v, g, beta, A_log, dt_bias, h0


def _assert_close(name, ref, actual, atol=3e-2, rtol=2e-2):
    diff = (ref.float() - actual.float()).abs()
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()
    assert torch.allclose(ref.float(), actual.float(), atol=atol, rtol=rtol), (
        f"{name}: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}, atol={atol}, rtol={rtol}"
    )


def _run_gva(
    q,
    k,
    v,
    g,
    beta,
    A_log,
    dt_bias,
    h0,
    *,
    output_final_state,
    cu_seqlens=None,
    flatten_dt_bias=False,
):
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
            dt_bias=dt_bias.reshape(-1) if flatten_dt_bias else dt_bias,
            initial_state=h0,
            output_final_state=output_final_state,
            use_beta_sigmoid_in_kernel=True,
            safe_gate=True,
            lower_bound=-5.0,
            **kwargs,
        )


@pytest.mark.parametrize(
    ("B", "T", "H", "HV", "with_state", "final_state", "flatten_dt_bias"),
    [
        pytest.param(1, 16, 1, 2, False, True, False, id="B1-T16-H1-HV2-aligned"),
        pytest.param(1, 17, 1, 2, True, True, False, id="B1-T17-H1-HV2-tail-init_state"),
        pytest.param(2, 32, 2, 4, True, True, False, id="B2-T32-H2-HV4-batched"),
    ],
)
def test_kda_prefill_gva_sm80_dense(B, T, H, HV, with_state, final_state, flatten_dt_bias):
    q, k, v, g, beta, A_log, dt_bias, h0 = _make_gva_inputs(B, T, H, HV, with_state=with_state)

    o_ref, ht_ref = torch_kda_prefill_gva_ref(q, k, v, g, beta, A_log, dt_bias, initial_state=h0)
    o_k, ht_k = _run_gva(
        q,
        k,
        v,
        g,
        beta,
        A_log,
        dt_bias,
        h0,
        output_final_state=final_state,
        flatten_dt_bias=flatten_dt_bias,
    )

    _assert_close("output", o_ref, o_k)
    if final_state:
        _assert_close("state", ht_ref, ht_k)
    else:
        assert ht_k is None


@pytest.mark.parametrize(
    ("cu", "H", "HV", "with_state", "final_state", "flatten_dt_bias"),
    [
        pytest.param([0, 15, 32, 63], 2, 4, True, True, False, id="cu[0,15,32,63]-H2-HV4-init_state"),
        pytest.param([0, 16, 48], 1, 4, False, False, True, id="cu[0,16,48]-H1-HV4-flat_dt_bias"),
    ],
)
def test_kda_prefill_gva_sm80_varlen(cu, H, HV, with_state, final_state, flatten_dt_bias):
    cu_t = torch.tensor(cu, dtype=torch.int32, device="cuda")
    total_t = cu[-1]
    q, k, v, g, beta, A_log, dt_bias, h0 = _make_gva_inputs(1, total_t, H, HV, with_state=with_state, n_state=len(cu) - 1)

    o_ref, ht_ref = torch_kda_prefill_gva_ref(q, k, v, g, beta, A_log, dt_bias, initial_state=h0, cu_seqlens=cu_t)
    o_k, ht_k = _run_gva(
        q,
        k,
        v,
        g,
        beta,
        A_log,
        dt_bias,
        h0,
        output_final_state=final_state,
        cu_seqlens=cu_t,
        flatten_dt_bias=flatten_dt_bias,
    )

    _assert_close("output", o_ref, o_k)
    if final_state:
        _assert_close("state", ht_ref, ht_k)
    else:
        assert ht_k is None


def test_kda_prefill_gva_sm80_state_transposed():
    B, T, H, HV = 1, 17, 1, 2
    q, k, v, g, beta, A_log, dt_bias, h0 = _make_gva_inputs(B, T, H, HV, with_state=True, seed=77)

    o_ref, ht_ref = torch_kda_prefill_gva_ref(q, k, v, g, beta, A_log, dt_bias, initial_state=h0)
    h0_t = h0.transpose(-1, -2).contiguous()
    out = torch.empty_like(v)
    ht_t = torch.empty_like(h0_t)

    from cula.ops.kda.sm80.fwd import flash_kda_fwd

    with torch.no_grad():
        flash_kda_fwd(
            q,
            k,
            v,
            g,
            beta,
            D**-0.5,
            out,
            A_log,
            dt_bias,
            -5.0,
            initial_state=h0_t,
            final_state=ht_t,
            state_transposed=True,
        )
    _assert_close("output", o_ref, out)
    _assert_close("state transposed", ht_ref, ht_t.transpose(-1, -2))


def _call_gva(
    q,
    k,
    v,
    g,
    beta,
    A_log,
    dt_bias,
    *,
    initial_state=None,
    final_state=None,
    output_final_state=False,
    out=None,
):
    kwargs = {}
    if final_state is not None:
        kwargs["final_state"] = final_state
    if out is not None:
        kwargs["out"] = out
    return kda_prefill(
        q,
        k,
        v,
        g,
        beta,
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_beta_sigmoid_in_kernel=True,
        safe_gate=True,
        lower_bound=-5.0,
        **kwargs,
    )


def test_kda_prefill_gva_sm80_rejects_invalid_ratios():
    B, T = 1, 16
    q, k, v, g, beta, A_log, dt_bias, _ = _make_gva_inputs(B, T, 2, 2, with_state=False, seed=90)
    # HV < H
    _, _, v1, g1, beta1, A1, dt1, _ = _make_gva_inputs(B, T, 2, 1, with_state=False, seed=91)
    with pytest.raises(ValueError, match="grouped-value attention"):
        _call_gva(q, k, v1, g1, beta1, A1, dt1)
    # HV % H != 0
    _, _, v3, g3, beta3, A3, dt3, _ = _make_gva_inputs(B, T, 2, 3, with_state=False, seed=92)
    with pytest.raises(ValueError, match="grouped-value attention"):
        _call_gva(q, k, v3, g3, beta3, A3, dt3)


def test_kda_prefill_gva_sm80_rejects_bad_shapes():
    B, T, H, HV = 1, 16, 1, 2
    q, k, v, g, beta, A_log, dt_bias, h0 = _make_gva_inputs(B, T, H, HV, with_state=True, seed=94)

    with pytest.raises(ValueError, match="q/k shapes must match"):
        _call_gva(q, torch.zeros(B, T, H + 1, D, dtype=torch.bfloat16, device="cuda"), v, g, beta, A_log, dt_bias)
    with pytest.raises(ValueError, match="v/g shapes must match"):
        _call_gva(q, k, v, torch.zeros(B, T, H, D, dtype=torch.bfloat16, device="cuda"), beta, A_log, dt_bias)
    with pytest.raises(ValueError, match="beta shape mismatch"):
        _call_gva(q, k, v, g, torch.zeros(B, T, H, dtype=torch.bfloat16, device="cuda"), A_log, dt_bias)
    with pytest.raises(ValueError, match=r"A_log must be float32 with shape \(2,\)"):
        _call_gva(q, k, v, g, beta, torch.zeros(H, dtype=torch.float32, device="cuda"), dt_bias)
    with pytest.raises(ValueError, match=r"dt_bias must be float32 with shape \(2, 128\)"):
        _call_gva(q, k, v, g, beta, A_log, torch.zeros(H, D, dtype=torch.float32, device="cuda"))
    with pytest.raises(ValueError, match="initial_state shape must be"):
        _call_gva(
            q,
            k,
            v,
            g,
            beta,
            A_log,
            dt_bias,
            initial_state=torch.zeros(1, H, D, D, dtype=torch.float32, device="cuda"),
            output_final_state=True,
        )
    with pytest.raises(ValueError, match="final_state shape must be"):
        _call_gva(
            q,
            k,
            v,
            g,
            beta,
            A_log,
            dt_bias,
            final_state=torch.zeros(1, H, D, D, dtype=torch.float32, device="cuda"),
            output_final_state=True,
        )
    with pytest.raises(ValueError, match="out must be contiguous bfloat16 with shape"):
        _call_gva(q, k, v, g, beta, A_log, dt_bias, out=torch.empty_like(q))
    assert h0.shape == (1, HV, D, D)


def test_kda_prefill_gva_sm80_rejects_bad_dtype_contiguity_alignment_device():
    B, T, H, HV = 1, 16, 1, 2
    q, k, v, g, beta, A_log, dt_bias, _ = _make_gva_inputs(B, T, H, HV, with_state=False, seed=95)

    with pytest.raises(TypeError, match="q must be a CUDA bfloat16 tensor"):
        _call_gva(q.float(), k, v, g, beta, A_log, dt_bias)
    with pytest.raises(TypeError, match="k must be a CUDA bfloat16 tensor"):
        _call_gva(q, k.float(), v, g, beta, A_log, dt_bias)
    with pytest.raises(ValueError, match="A_log must be float32 with shape"):
        _call_gva(q, k, v, g, beta, A_log.bfloat16(), dt_bias)
    with pytest.raises(TypeError, match="beta must be in bfloat16 or float32"):
        _call_gva(q, k, v, g, beta.half(), A_log, dt_bias)
    with pytest.raises(TypeError, match="g must be a CUDA bfloat16 tensor"):
        _call_gva(q, k, v, g.cpu(), beta, A_log, dt_bias)

    q_noncontig = torch.zeros(B, T, H, 2 * D, dtype=torch.bfloat16, device="cuda")[..., ::2]
    assert not q_noncontig.is_contiguous()
    with pytest.raises(ValueError, match="must be contiguous"):
        _call_gva(q_noncontig, k, v, g, beta, A_log, dt_bias)

    flat = torch.empty(v.numel() + 1, dtype=torch.bfloat16, device="cuda")
    v_misaligned = flat[1:].view_as(v)
    assert v_misaligned.data_ptr() % 16 != 0
    with pytest.raises(ValueError, match="16-byte aligned"):
        _call_gva(q, k, v_misaligned, g, beta, A_log, dt_bias)

    a_flat = torch.empty(HV + 1, dtype=torch.float32, device="cuda")
    a_misaligned = a_flat[1:]
    a_misaligned.copy_(A_log)
    assert a_misaligned.data_ptr() % 16 != 0
    with pytest.raises(ValueError, match="A_log data pointer must be 16-byte aligned"):
        _call_gva(q, k, v, g, beta, a_misaligned, dt_bias)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
