#!/usr/bin/env python3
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

"""
Unit tests for la_decode (CuTe DSL Lightning Attention decode kernel).

Compares against:
  1. PyTorch reference implementation
  2. fla fused_recurrent_fwd (if available)
"""

import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))


from cula.ops.lightning.decode import linear_attention_decode

pytestmark = pytest.mark.cula_slow

try:
    from fla.ops.common.fused_recurrent import fused_recurrent_fwd

    HAS_FLA = True
except ImportError:
    HAS_FLA = False


# ---------------------------------------------------------------------------
# PyTorch reference
# ---------------------------------------------------------------------------
def torch_la_decode_ref(q, k, v, state, decay_scales, scale):
    """
    Pure PyTorch reference for single-token linear attention decode.

    Args:
        q, k: [B, H, D] bf16
        v: [B, HV, D] bf16
        state: [B, HV, D, D] fp32  (K x V layout)
        decay_scales: [HV] or [H] fp32 (positive values; kernel does exp(-decay))
        scale: float

    Returns:
        o: [B, HV, D] bf16
        state_new: [B, HV, D, D] fp32
    """
    B, H, D = q.shape
    HV = v.shape[1]
    assert HV >= H and HV % H == 0, f"HV ({HV}) must be >= H ({H}) and divisible by H"
    group_size = HV // H
    if group_size > 1:
        q = q.repeat_interleave(group_size, dim=1)
        k = k.repeat_interleave(group_size, dim=1)
    if decay_scales.shape[0] == H and HV != H:
        decay_scales = decay_scales.repeat_interleave(group_size)

    q_f = q.float() * scale
    k_f = k.float()
    v_f = v.float()

    decay = torch.exp(-decay_scales).view(1, HV, 1, 1)  # [1, HV, 1, 1]
    state_new = state * decay + k_f.unsqueeze(-1) * v_f.unsqueeze(-2)  # [B,HV,D,D]
    o = torch.einsum("bhk,bhkv->bhv", q_f, state_new)  # [B,HV,D]
    return o.to(torch.bfloat16), state_new


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def make_inputs(B, H, D, HV=None, device="cuda", seed=42):
    torch.manual_seed(seed)
    HV = H if HV is None else HV
    q = torch.randn(B, H, D, device=device, dtype=torch.bfloat16)
    k = torch.randn(B, H, D, device=device, dtype=torch.bfloat16)
    v = torch.randn(B, HV, D, device=device, dtype=torch.bfloat16)
    state = torch.randn(B, HV, D, D, device=device, dtype=torch.float32) * 0.01
    return q, k, v, state


def run_la_decode(q, k, v, state_4d, decay_scales, scale):
    """Run la_decode with proper state layout conversion."""
    B, H, D = q.shape
    HV = v.shape[1]
    assert state_4d.shape == (B, HV, D, D)

    # la_decode kernel expects BHVK layout: [B*HV, V, K]
    # Reference/test state is BHKV: [B, HV, K, V] -> transpose to BHVK
    state_cute = state_4d.clone().transpose(-1, -2).contiguous().reshape(B * HV, D, D)
    out = torch.zeros(B, HV, D, device=q.device, dtype=torch.bfloat16)
    s_offsets = torch.arange(B, device=q.device, dtype=torch.int32)

    linear_attention_decode(
        q,
        k,
        v,
        state_cute,
        out,
        softmax_scale=scale,
        stride_q=0,
        stride_k=0,
        stride_v=0,
        stride_s=0,
        stride_o=0,
        s_offsets=s_offsets,
        decay_scales=decay_scales,
        HEAD_DIM=D,
        K_SPLIT_DIM=D,
        V_SPLIT_DIM=D,
    )
    # Convert output state back from BHVK to BHKV for comparison
    state_out = state_cute.reshape(B, HV, D, D).transpose(-1, -2).contiguous()
    return out, state_out


# ---------------------------------------------------------------------------
# Tests vs PyTorch reference
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("B", [1, 2, 4, 8, 16, 32, 64, 128, 256])
def test_output_vs_torch_ref(B):
    H, D = 32, 128
    scale = D**-0.5
    layer_idx, num_layers = 12, 24
    decay_scales = (8 / H * (1 - layer_idx / num_layers)) * torch.arange(H, device="cuda", dtype=torch.float32)

    q, k, v, state = make_inputs(B, H, D)
    o_ref, state_ref = torch_la_decode_ref(q, k, v, state, decay_scales, scale)
    o_cute, state_cute = run_la_decode(q, k, v, state, decay_scales, scale)

    # Output check
    rmse = torch.sqrt(torch.mean((o_cute.float() - o_ref.float()) ** 2)).item()
    max_ref = torch.abs(o_ref.float()).max().item()
    rel_err = rmse / (max_ref + 1e-8)
    assert rel_err < 0.01, f"B={B}: output relative RMSE {rel_err:.6f} too large"

    # State check
    state_rmse = torch.sqrt(torch.mean((state_cute - state_ref) ** 2)).item()
    state_max = torch.abs(state_ref).max().item()
    state_rel = state_rmse / (state_max + 1e-8)
    assert state_rel < 0.001, f"B={B}: state relative RMSE {state_rel:.6f} too large"


@pytest.mark.parametrize("H", [8, 16, 32, 64])
def test_different_heads(H):
    B, D = 4, 128
    scale = D**-0.5
    decay_scales = 0.5 * torch.arange(H, device="cuda", dtype=torch.float32) / H

    q, k, v, state = make_inputs(B, H, D)
    o_ref, state_ref = torch_la_decode_ref(q, k, v, state, decay_scales, scale)
    o_cute, state_cute = run_la_decode(q, k, v, state, decay_scales, scale)

    rmse = torch.sqrt(torch.mean((o_cute.float() - o_ref.float()) ** 2)).item()
    max_ref = torch.abs(o_ref.float()).max().item()
    assert rmse / (max_ref + 1e-8) < 0.01, f"H={H}: output mismatch"

    state_rmse = torch.sqrt(torch.mean((state_cute - state_ref) ** 2)).item()
    state_max = torch.abs(state_ref).max().item()
    assert state_rmse / (state_max + 1e-8) < 0.001, f"H={H}: state mismatch"


@pytest.mark.parametrize("B", [2, 33])
@pytest.mark.parametrize("decay_head_space", ["qk", "value"])
def test_gva_output_vs_torch_ref(B, decay_head_space):
    H, HV, D = 8, 16, 128
    scale = D**-0.5
    decay_hv = 0.5 * torch.arange(HV, device="cuda", dtype=torch.float32) / HV
    decay_scales = decay_hv[:: HV // H] if decay_head_space == "qk" else decay_hv

    q, k, v, state = make_inputs(B, H, D, HV=HV)
    o_ref, state_ref = torch_la_decode_ref(q, k, v, state, decay_scales, scale)
    o_cute, state_cute = run_la_decode(q, k, v, state, decay_scales, scale)

    rmse = torch.sqrt(torch.mean((o_cute.float() - o_ref.float()) ** 2)).item()
    max_ref = torch.abs(o_ref.float()).max().item()
    assert rmse / (max_ref + 1e-8) < 0.01, f"GVA B={B}: output mismatch"

    state_rmse = torch.sqrt(torch.mean((state_cute - state_ref) ** 2)).item()
    state_max = torch.abs(state_ref).max().item()
    assert state_rmse / (state_max + 1e-8) < 0.001, f"GVA B={B}: state mismatch"


@pytest.mark.cula_fast
def test_decode_cache_distinguishes_packed_views_and_dtype():
    # Keep dimensions identical across calls so only the DLPack specialization changes.
    torch.manual_seed(42)
    offsets = torch.arange(4, device="cuda", dtype=torch.int32)
    decay = torch.zeros(4, device="cuda")
    for dtype, packed in ((torch.bfloat16, False), (torch.bfloat16, True), (torch.float32, False)):
        q, k, v = torch.randn(4, 3, 4, 128, device="cuda", dtype=dtype).unbind(1)
        if not packed:
            q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        state = torch.zeros(16, 128, 128, device="cuda")
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
        linear_attention_decode(q, k, v, state, out, 1.0, 0, 0, 0, 0, 0, offsets, decay, 128, 128, 128)
        expected = v.float().unsqueeze(-1) * k.float().unsqueeze(-2)
        torch.testing.assert_close(state, expected.view_as(state), atol=0, rtol=0)
        ref = v.float() * (k.float() * q.float()).sum(-1, keepdim=True)
        torch.testing.assert_close(out.float(), ref, atol=1e-4, rtol=5e-3)


@pytest.mark.skipif(not HAS_FLA, reason="fla not available")
def test_decode_benchmark_reuses_warmed_kernel(monkeypatch):
    from benchmarks import bench_la_decode_vs_fla as bench

    # Exercise both dispatch paths without running the full timing loop.
    def run_once(fn):
        fn()
        return 1.0

    monkeypatch.setattr(bench, "benchmark_cuda_fn", run_once)
    result = bench.run_config(B=2, H=2, HV=4, K=128, V=128, layer_idx=12, num_layers=24)
    assert result["output_relative_rms_error"] < 0.01
    assert result["state_relative_rms_error"] < 0.001


def test_zero_decay():
    """With decay=0, state_new = state_old + k⊗v (no decay applied)."""
    B, H, D = 2, 32, 128
    scale = D**-0.5
    decay_scales = torch.zeros(H, device="cuda", dtype=torch.float32)

    q, k, v, state = make_inputs(B, H, D)
    o_ref, state_ref = torch_la_decode_ref(q, k, v, state, decay_scales, scale)
    o_cute, state_cute = run_la_decode(q, k, v, state, decay_scales, scale)

    rmse = torch.sqrt(torch.mean((o_cute.float() - o_ref.float()) ** 2)).item()
    max_ref = torch.abs(o_ref.float()).max().item()
    assert rmse / (max_ref + 1e-8) < 0.01, "zero decay: output mismatch"


@pytest.mark.cula_fast
def test_zero_state():
    """With zero initial state, output = q @ (k⊗v) * scale."""
    B, H, D = 4, 32, 128
    scale = D**-0.5
    decay_scales = 0.3 * torch.ones(H, device="cuda", dtype=torch.float32)

    q, k, v, _ = make_inputs(B, H, D)
    state = torch.zeros(B, H, D, D, device="cuda", dtype=torch.float32)

    o_ref, state_ref = torch_la_decode_ref(q, k, v, state, decay_scales, scale)
    o_cute, state_cute = run_la_decode(q, k, v, state, decay_scales, scale)

    rmse = torch.sqrt(torch.mean((o_cute.float() - o_ref.float()) ** 2)).item()
    max_ref = torch.abs(o_ref.float()).max().item()
    assert rmse / (max_ref + 1e-8) < 0.01, "zero state: output mismatch"


# ---------------------------------------------------------------------------
# Tests vs fla fused_recurrent
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not HAS_FLA, reason="fla not available")
@pytest.mark.parametrize("B", [1, 8, 32, 128])
def test_vs_fla(B):
    H, D = 32, 128
    scale = D**-0.5
    g_gamma = -(8 / H * 0.5) * torch.arange(H, device="cuda", dtype=torch.float32)
    decay_scales = -g_gamma

    q, k, v, state = make_inputs(B, H, D)

    # fla
    q_4d = q.unsqueeze(1)  # [B,1,H,D]
    k_4d = k.unsqueeze(1)
    v_4d = v.unsqueeze(1)
    with torch.no_grad():
        o_fla, _ = fused_recurrent_fwd(
            q_4d,
            k_4d,
            v_4d,
            g_gamma=g_gamma,
            scale=scale,
            initial_state=state.clone(),
            output_final_state=True,
        )
    o_fla = o_fla.squeeze(1).to(torch.bfloat16)  # [B,H,D]

    # la_decode
    o_cute, _ = run_la_decode(q, k, v, state, decay_scales, scale)

    rmse = torch.sqrt(torch.mean((o_cute.float() - o_fla.float()) ** 2)).item()
    max_ref = torch.abs(o_fla.float()).max().item()
    assert rmse / (max_ref + 1e-8) < 0.005, f"B={B}: vs fla mismatch, rel_rmse={rmse / (max_ref + 1e-8):.6f}"

    # ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_FLA, reason="fla not available")
@pytest.mark.parametrize("B", [2, 33])
def test_gva_vs_fla(B):
    H, HV, D = 8, 16, 128
    scale = D**-0.5
    g_gamma = -(8 / HV * 0.5) * torch.arange(HV, device="cuda", dtype=torch.float32)
    decay_scales = -g_gamma
    group_size = HV // H

    q, k, v, state = make_inputs(B, H, D, HV=HV)

    q_4d = q.repeat_interleave(group_size, dim=1).unsqueeze(1)
    k_4d = k.repeat_interleave(group_size, dim=1).unsqueeze(1)
    v_4d = v.unsqueeze(1)
    with torch.no_grad():
        o_fla, _ = fused_recurrent_fwd(
            q_4d,
            k_4d,
            v_4d,
            g_gamma=g_gamma,
            scale=scale,
            initial_state=state.clone(),
            output_final_state=True,
        )
    o_fla = o_fla.squeeze(1).to(torch.bfloat16)

    o_cute, _ = run_la_decode(q, k, v, state, decay_scales, scale)

    rmse = torch.sqrt(torch.mean((o_cute.float() - o_fla.float()) ** 2)).item()
    max_ref = torch.abs(o_fla.float()).max().item()
    assert rmse / (max_ref + 1e-8) < 0.005, f"GVA B={B}: vs fla mismatch, rel_rmse={rmse / (max_ref + 1e-8):.6f}"


# End-to-End Prefill -> Decode Test
# ---------------------------------------------------------------------------
@pytest.mark.sm100_only
@pytest.mark.parametrize("H, HV", [(8, 8), (4, 8)])
def test_prefill_decode_e2e(H, HV):
    """Verify prefill output state passes directly into decode without transpose."""
    from cula.ops.lightning.prefill_sm100 import lightning_attn_fwd

    B, S, D = 2, 64, 128
    scale = D**-0.5
    decay_scales = 0.5 * torch.arange(HV, device="cuda", dtype=torch.float32) / HV

    # Dummy prefill tokens
    q_pre = torch.randn(B, S, H, D, device="cuda", dtype=torch.bfloat16)
    k_pre = torch.randn(B, S, H, D, device="cuda", dtype=torch.bfloat16)
    v_pre = torch.randn(B, S, HV, D, device="cuda", dtype=torch.bfloat16)

    # 1. Run Prefill (Generates BHVK ht)
    _, ht = lightning_attn_fwd(q_pre, k_pre, v_pre, decay_scales, scale=scale, output_final_state=True)

    # Prefill outputs BHVK; convert to BHKV for reference and run_la_decode helper
    ht_kv = ht.transpose(-1, -2).contiguous()

    # Dummy decode tokens
    q_dec = torch.randn(B, H, D, device="cuda", dtype=torch.bfloat16)
    k_dec = torch.randn(B, H, D, device="cuda", dtype=torch.bfloat16)
    v_dec = torch.randn(B, HV, D, device="cuda", dtype=torch.bfloat16)

    # 2. Run Decode (run_la_decode handles BHKV→BHVK internally)
    out_dec, state_new = run_la_decode(q_dec, k_dec, v_dec, ht_kv, decay_scales, scale)

    # 3. Check against PyTorch reference (BHKV state)
    out_ref, state_new_ref = torch_la_decode_ref(q_dec, k_dec, v_dec, ht_kv, decay_scales, scale)

    rmse = torch.sqrt(torch.mean((out_dec.float() - out_ref.float()) ** 2)).item()
    max_ref = torch.abs(out_ref.float()).max().item()
    assert rmse / (max_ref + 1e-8) < 0.01, "E2E Output mismatch"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])


@pytest.mark.cula_fast
def test_decode_reuses_compiled_kernel_across_batch_and_pool_sizes(monkeypatch):
    """Dynamic B and pool dimensions must reuse one compiled kernel per small/big regime."""
    from cula.ops.lightning import decode_sm80
    from cula.ops.lightning.decode import _get_compiled_kernel, _get_decode_cache

    _get_compiled_kernel.cache_clear()
    # The dedicated SM80 path resolves static (B, H, HV, pool_rows) variants in
    # a shared Python handle. Count actual compilations so a shared handle cannot
    # hide per-batch/pool recompilation on SM80.
    compile_calls = []
    orig_compile_variant = decode_sm80._compile_variant

    def counted_compile_variant(*key):
        compile_calls.append(key)
        return orig_compile_variant(*key)

    monkeypatch.setattr(decode_sm80, "_compile_variant", counted_compile_variant)
    monkeypatch.setattr(decode_sm80, "_compiled_variants", {})
    H, HV, D = 4, 8, 128
    scale = D**-0.5
    decay = torch.linspace(0.01, 0.2, HV, device="cuda", dtype=torch.float32)

    small_caches = []
    for B, pool_size in ((1, 8), (3, 16), (17, 32), (32, 48)):
        q, k, v, state_k = make_inputs(B, H, D, HV=HV, seed=B)
        pool = torch.zeros(pool_size, HV, D, D, device="cuda", dtype=torch.float32)
        offsets = torch.arange(B, device="cuda", dtype=torch.int32)
        pool[offsets] = state_k.transpose(-1, -2)
        pool_flat = pool.view(pool_size * HV, D, D)
        out = torch.empty(B, HV, D, device="cuda", dtype=torch.bfloat16)

        linear_attention_decode(q, k, v, pool_flat, out, scale, 0, 0, 0, 0, 0, offsets, decay, D, D, D)
        small_caches.append(_get_decode_cache(q, k, v, pool_flat, scale))

        o_ref, s_ref = torch_la_decode_ref(q, k, v, state_k, decay, scale)
        torch.testing.assert_close(out.float(), o_ref.float(), atol=5e-2, rtol=5e-2)
        actual_state = pool[offsets].transpose(-1, -2)
        torch.testing.assert_close(actual_state, s_ref, atol=1e-3, rtol=1e-3)

    big_caches = []
    for B, pool_size in ((33, 48), (48, 64), (64, 96)):
        q, k, v, state_k = make_inputs(B, H, D, HV=HV, seed=B)
        pool = torch.zeros(pool_size, HV, D, D, device="cuda", dtype=torch.float32)
        offsets = torch.arange(B, device="cuda", dtype=torch.int32)
        pool[offsets] = state_k.transpose(-1, -2)
        pool_flat = pool.view(pool_size * HV, D, D)
        out = torch.empty(B, HV, D, device="cuda", dtype=torch.bfloat16)

        linear_attention_decode(q, k, v, pool_flat, out, scale, 0, 0, 0, 0, 0, offsets, decay, D, D, D)
        big_caches.append(_get_decode_cache(q, k, v, pool_flat, scale))

        o_ref, s_ref = torch_la_decode_ref(q, k, v, state_k, decay, scale)
        torch.testing.assert_close(out.float(), o_ref.float(), atol=5e-2, rtol=5e-2)
        actual_state = pool[offsets].transpose(-1, -2)
        torch.testing.assert_close(actual_state, s_ref, atol=1e-3, rtol=1e-3)

    assert all(c is small_caches[0] for c in small_caches)
    assert all(c is big_caches[0] for c in big_caches)
    assert small_caches[0] is not big_caches[0]
    assert _get_compiled_kernel.cache_info().misses == 2
    if torch.cuda.get_device_capability()[0] == 8:
        # Four small-regime and three big-regime (B, pool_rows) variants.
        assert len(compile_calls) == 7
        assert len(set(compile_calls)) == 7
    else:
        assert compile_calls == []

    # Regression: a B=1 sliced output/offsets view with non-standard batch stride
    # passes is_contiguous(); compiling/running it first must not break a subsequent
    # standard contiguous multi-batch call sharing the same cache entry.
    _get_compiled_kernel.cache_clear()
    out_buf = torch.full((2, HV, D), -99.0, device="cuda", dtype=torch.bfloat16)
    out_sliced = out_buf[::2]  # shape (1, HV, D), stride (2*HV*D, D, 1)
    assert out_sliced.is_contiguous() and out_sliced.stride(0) == 2 * HV * D
    q1, k1, v1, state_k1 = make_inputs(1, H, D, HV=HV, seed=101)
    pool1 = torch.zeros(4, HV, D, D, device="cuda", dtype=torch.float32)
    offsets_buf = torch.tensor([2, 0], device="cuda", dtype=torch.int32)
    offsets1 = offsets_buf[::2]  # shape (1,), stride (2,)
    pool1[offsets1] = state_k1.transpose(-1, -2)
    pool1_flat = pool1.view(4 * HV, D, D)
    linear_attention_decode(q1, k1, v1, pool1_flat, out_sliced, scale, 0, 0, 0, 0, 0, offsets1, decay, D, D, D)
    o1_ref, s1_ref = torch_la_decode_ref(q1, k1, v1, state_k1, decay, scale)
    torch.testing.assert_close(out_sliced.float(), o1_ref.float(), atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(pool1[offsets1].transpose(-1, -2), s1_ref, atol=1e-3, rtol=1e-3)
    assert (out_buf[1] == -99.0).all()

    q3, k3, v3, state_k3 = make_inputs(3, H, D, HV=HV, seed=103)
    pool3 = torch.zeros(6, HV, D, D, device="cuda", dtype=torch.float32)
    offsets3 = torch.tensor([0, 3, 5], device="cuda", dtype=torch.int32)
    pool3[offsets3] = state_k3.transpose(-1, -2)
    pool3_flat = pool3.view(6 * HV, D, D)
    out3 = torch.empty(3, HV, D, device="cuda", dtype=torch.bfloat16)
    linear_attention_decode(q3, k3, v3, pool3_flat, out3, scale, 0, 0, 0, 0, 0, offsets3, decay, D, D, D)
    o3_ref, s3_ref = torch_la_decode_ref(q3, k3, v3, state_k3, decay, scale)
    torch.testing.assert_close(out3.float(), o3_ref.float(), atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(pool3[offsets3].transpose(-1, -2), s3_ref, atol=1e-3, rtol=1e-3)
    assert _get_compiled_kernel.cache_info().misses == 1


@pytest.mark.cula_fast
def test_decode_rejects_shifted_output_overlap_and_allows_exact_inplace_v():
    """Shifted out/v views on cache hits must fail before mutating state; exact in-place v stays valid."""
    from cula.ops.lightning.decode import _get_compiled_kernel

    _get_compiled_kernel.cache_clear()
    H, HV, D = 1, 1, 128
    scale = D**-0.5
    decay = torch.tensor([0.1], device="cuda", dtype=torch.float32)

    for B in (2, 33):
        # 1. Warm the regime cache with disjoint tensors.
        q_w, k_w, v_w, state_w = make_inputs(B, H, D, HV=HV, seed=200 + B)
        pool_w = torch.zeros(B + 2, HV, D, D, device="cuda", dtype=torch.float32)
        off_w = torch.arange(B, device="cuda", dtype=torch.int32)
        pool_w[off_w] = state_w.transpose(-1, -2)
        out_w = torch.empty(B, HV, D, device="cuda", dtype=torch.bfloat16)
        linear_attention_decode(
            q_w, k_w, v_w, pool_w.view((B + 2) * HV, D, D), out_w, scale, 0, 0, 0, 0, 0, off_w, decay, D, D, D
        )

        # 2. Shifted overlap between v and out hitting the cached kernel must raise and leave state untouched.
        q, k, _, state_k = make_inputs(B, H, D, HV=HV, seed=300 + B)
        buf = torch.randn((B + 1) * HV * D, device="cuda", dtype=torch.bfloat16)
        v_shifted = buf[: B * HV * D].view(B, HV, D)
        out_shifted = buf[HV * D :].view(B, HV, D)
        pool = torch.zeros(B + 2, HV, D, D, device="cuda", dtype=torch.float32)
        offsets = torch.arange(B, device="cuda", dtype=torch.int32)
        pool[offsets] = state_k.transpose(-1, -2)
        pool_before = pool.clone()
        with pytest.raises(ValueError, match="overlap"):
            linear_attention_decode(
                q, k, v_shifted, pool.view((B + 2) * HV, D, D), out_shifted, scale, 0, 0, 0, 0, 0, offsets, decay, D, D, D
            )
        torch.testing.assert_close(pool, pool_before, atol=0.0, rtol=0.0)

        # 3. Overlapping out with q must also raise without touching state.
        with pytest.raises(ValueError, match="overlap"):
            linear_attention_decode(
                q, k, v_shifted, pool.view((B + 2) * HV, D, D), q, scale, 0, 0, 0, 0, 0, offsets, decay, D, D, D
            )
        torch.testing.assert_close(pool, pool_before, atol=0.0, rtol=0.0)

        # 4. Exact in-place out aliasing v must remain supported and numerically accurate.
        v_inplace = v_shifted.clone()
        pool_in = pool_before.clone()
        o_ref, s_ref = torch_la_decode_ref(q, k, v_inplace.clone(), state_k, decay, scale)
        linear_attention_decode(
            q, k, v_inplace, pool_in.view((B + 2) * HV, D, D), v_inplace, scale, 0, 0, 0, 0, 0, offsets, decay, D, D, D
        )
        torch.testing.assert_close(v_inplace.float(), o_ref.float(), atol=5e-2, rtol=5e-2)
        torch.testing.assert_close(pool_in[offsets].transpose(-1, -2), s_ref, atol=1e-3, rtol=1e-3)
