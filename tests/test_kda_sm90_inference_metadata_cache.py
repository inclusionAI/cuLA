# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import weakref
from contextlib import nullcontext

import pytest
import torch

from cula.kda import flashkda_prefill as cula_kda_prefill
from cula.ops.kda.sm90 import fwd as sm90_fwd


def _is_sm90() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


def _make_varlen_inputs(T: int = 32, H: int = 2, D: int = 128, seed: int = 0):
    torch.manual_seed(seed)
    B = 1
    q = torch.randn(B, T, H, D, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(B, T, H, D, dtype=torch.bfloat16, device="cuda")
    v = torch.randn(B, T, H, D, dtype=torch.bfloat16, device="cuda")
    g = torch.randn(B, T, H, D, dtype=torch.bfloat16, device="cuda")
    beta = torch.randn(B, T, H, dtype=torch.float32, device="cuda").sigmoid().to(torch.bfloat16)
    A_log = torch.randn(H, dtype=torch.float32, device="cuda")
    dt_bias = torch.randn(H * D, dtype=torch.float32, device="cuda")
    return q, k, v, g, beta, A_log, dt_bias


@pytest.mark.skipif(not _is_sm90(), reason="SM90 KDA prefill requires Hopper GPU")
def test_sm90_varlen_inference_cu_seqlens_inplace_mutation():
    q, k, v, g, beta, A_log, dt_bias = _make_varlen_inputs(T=32, H=2, D=128, seed=0)
    cu_before = [0, 16, 32]
    cu_after = [0, 8, 32]

    def call(cu, cu_cpu=None):
        return cula_kda_prefill(
            q,
            k,
            v,
            g,
            beta,
            A_log=A_log,
            dt_bias=dt_bias,
            cu_seqlens=cu,
            cu_seqlens_cpu=cu_cpu,
            output_final_state=True,
            safe_gate=True,
            lower_bound=-5.0,
        )

    with torch.inference_mode():
        cu = torch.tensor(cu_before, dtype=torch.int32, device="cuda")
        assert torch.is_inference(cu)
        o_before, _ = call(cu)
        cu.copy_(torch.tensor(cu_after, dtype=torch.int32, device="cuda"))
        o_after, _ = call(cu)
        fresh = torch.tensor(cu_after, dtype=torch.int32, device="cuda")
        o_fresh, _ = call(fresh)

    assert not torch.equal(o_before, o_fresh)
    torch.testing.assert_close(o_after, o_fresh, atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sm90_varlen_inference_cpu_mirror_caches_by_values_and_tracks_mutation():
    sm90_fwd._VARLEN_METADATA_CACHE.clear()
    sm90_fwd._VARLEN_VALUES_METADATA_CACHE.clear()

    with torch.inference_mode():
        cu_gpu = torch.tensor([0, 16, 32], dtype=torch.int32, device="cuda")
        cu_cpu = torch.tensor([0, 16, 32], dtype=torch.int32, device="cpu")
        assert torch.is_inference(cu_gpu)

        meta1 = sm90_fwd._get_or_build_varlen_metadata(cu_gpu, cu_seqlens_cpu=cu_cpu)
        meta2 = sm90_fwd._get_or_build_varlen_metadata(cu_gpu, cu_seqlens_cpu=cu_cpu)
        assert meta2 is meta1
        assert not torch.is_inference(meta1.tile_starts)

        cu_gpu.copy_(torch.tensor([0, 8, 32], dtype=torch.int32, device="cuda"))
        cu_cpu.copy_(torch.tensor([0, 8, 32], dtype=torch.int32, device="cpu"))
        meta3 = sm90_fwd._get_or_build_varlen_metadata(cu_gpu, cu_seqlens_cpu=cu_cpu)
        assert meta3 is not meta1
        assert meta3.seq_lens == (8, 24)


@pytest.mark.skipif(not _is_sm90(), reason="SM90 KDA prefill requires Hopper GPU")
@pytest.mark.parametrize(
    "use_cp,cu_vals,switch_device",
    [
        (False, [0, 10, 32], False),
        (False, [0, 128, 256], False),
        (True, [0, 2049, 4096], False),
        ("direct", [0, 2049, 4096], False),
        pytest.param(False, [0, 128, 256], True, id="switched-serial"),
        pytest.param("direct", [0, 2049, 4096], True, id="switched-cp"),
    ],
)
def test_sm90_varlen_inference_cuda_graph_capture_with_cpu_mirror(use_cp, cu_vals, switch_device):
    if switch_device and torch.cuda.device_count() < 2:
        pytest.skip("Nested device switch requires a second CUDA device")
    from cula.ops.kda.sm90 import k2
    from cula.ops.kda.sm90.cp import merge

    order_cache = k2._IDENTITY_ORDER_CACHE
    merge_cache = merge._PER_SEQ_TENSOR_CACHE
    order_cache.clear()
    merge_cache.clear()
    q, k, v, g, beta, A_log, dt_bias = _make_varlen_inputs(T=cu_vals[-1], H=2, D=128, seed=1)

    sm90_fwd._VARLEN_METADATA_CACHE.clear()
    sm90_fwd._VARLEN_VALUES_METADATA_CACHE.clear()

    capture_stream = torch.cuda.Stream()
    with torch.inference_mode():
        cu_gpu = torch.tensor(cu_vals, dtype=torch.int32, device="cuda")
        cu_cpu = torch.tensor(cu_vals, dtype=torch.int32, device="cpu")
        out_graph = torch.empty_like(v)
        final_state_graph = torch.empty(2, 2, 128, 128, dtype=torch.float32, device="cuda")

        def run(out, state, cu_gpu):
            if use_cp == "direct" or switch_device:
                from cula.ops.kda.sm90.cp import intracard_prefill

                launch = intracard_prefill if use_cp else sm90_fwd.flash_kda_fwd
                options = {"s_split": 4} if use_cp else {}
                launch(
                    q,
                    k,
                    v,
                    g,
                    beta,
                    scale=128**-0.5,
                    out=out,
                    A_log=A_log,
                    dt_bias=dt_bias.view(2, 128),
                    lower_bound=-5.0,
                    final_state=state,
                    cu_seqlens=cu_gpu,
                    cu_seqlens_cpu=cu_cpu,
                    **options,
                )
                return out, state
            return cula_kda_prefill(
                q,
                k,
                v,
                g,
                beta,
                A_log=A_log,
                dt_bias=dt_bias,
                cu_seqlens=cu_gpu,
                cu_seqlens_cpu=cu_cpu,
                use_intracard_cp=use_cp,
                output_final_state=True,
                safe_gate=True,
                lower_bound=-5.0,
                out=out,
                final_state=state,
            )

        # Warm up on the capture stream so value-keyed metadata, layout, and workspaces are cached.
        torch.cuda.synchronize()
        with torch.cuda.stream(capture_stream):
            out_ref, state_ref = run(out_graph.clone(), final_state_graph.clone(), cu_gpu)
            warmed_meta = sm90_fwd._get_or_build_varlen_metadata(cu_gpu, cu_seqlens_cpu=cu_cpu)
        capture_stream.synchronize()

        # Capture with unchanged boundaries: must reuse warmed metadata with zero D2H sync.
        graph = torch.cuda.CUDAGraph()
        scoped = use_cp or cu_vals[-1] == 256
        scope = sm90_fwd.varlen_graph_resources(graph) if scoped else nullcontext()
        other = (q.device.index + 1) % torch.cuda.device_count()
        if switch_device:
            torch.cuda.current_stream(other)  # Initialize before capture.
        with scope, torch.cuda.graph(graph, stream=capture_stream):
            with torch.cuda.device(other) if switch_device else nullcontext():
                out_captured, state_captured = run(out_graph, final_state_graph, cu_gpu)
                if switch_device:
                    assert torch.cuda.current_device() == other
            captured_meta = sm90_fwd._get_or_build_varlen_metadata(cu_gpu, cu_seqlens_cpu=cu_cpu)

        assert captured_meta is warmed_meta
        ref = weakref.ref(captured_meta)
        del captured_meta, warmed_meta
        if use_cp:
            (key,) = merge_cache
            index_refs = [weakref.ref(t) for t in merge_cache[key]]
        else:
            (key,) = order_cache
            index_refs = [weakref.ref(order_cache[key])]
        with torch.cuda.stream(capture_stream):
            for i in range(1, sm90_fwd._VARLEN_LAYOUT_CACHE_MAXSIZE + 2):
                mirror = torch.tensor([0, i, 512], dtype=torch.int32)
                sm90_fwd._get_or_build_varlen_metadata(mirror.cuda(), mirror)
                sm90_fwd._get_or_build_varlen_layout((i, 512 - i), q.device, torch.int32)
            if use_cp:
                for n in range(1, merge._PER_SEQ_TENSOR_CACHE_MAXSIZE + 2):
                    merge._get_per_seq_tensors(((0, n),), q.device)
            else:
                for n in range(3, k2._IDENTITY_ORDER_CACHE_MAXSIZE + 4):
                    k2._get_identity_order(n, q.device)
        capture_stream.synchronize()
        assert key not in (merge_cache if use_cp else order_cache)
        assert all(r() is not None for r in index_refs)
        assert all(meta is not ref() for meta in sm90_fwd._VARLEN_VALUES_METADATA_CACHE.values())
        assert ref() is not None
        out_graph.zero_()
        final_state_graph.zero_()
        graph.replay()
        torch.cuda.synchronize()

        torch.testing.assert_close(out_captured, out_ref, atol=0.0, rtol=0.0)
        torch.testing.assert_close(state_captured, state_ref, atol=0.0, rtol=0.0)
        del graph
        if not scoped:
            assert ref() is not None
            del cu_gpu
        assert ref() is None
        assert all(r() is None for r in index_refs)


@pytest.mark.skipif(not _is_sm90(), reason="SM90 KDA prefill requires Hopper GPU")
@pytest.mark.parametrize("bounds", [[1, 10, 32], [0, 10, 33], [0, 0, 32]])
def test_invalid_boundaries_not_cached(bounds):
    cu = torch.tensor(bounds, dtype=torch.int32, device="cuda")
    sm90_fwd._VARLEN_VALUES_METADATA_CACHE.clear()
    with pytest.raises(ValueError):
        sm90_fwd._get_or_build_varlen_metadata(cu, packed_len=32)
    assert not sm90_fwd._VARLEN_VALUES_METADATA_CACHE
    assert (id(cu), sm90_fwd._stream_key(cu.device)) not in sm90_fwd._VARLEN_METADATA_CACHE


@pytest.mark.skipif(not _is_sm90(), reason="SM90 KDA prefill requires Hopper GPU")
def test_shared_boundaries_release_replaced_arena_per_graph():
    stream = torch.cuda.Stream()
    cu = torch.tensor([0, 16], dtype=torch.int32, device="cuda")
    stream.wait_stream(torch.cuda.current_stream())

    def capture(size):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            ws = sm90_fwd._get_or_alloc_workspaces(size, size, size, size, cu.device, torch.bfloat16)[0]
            out = torch.empty_like(ws)
        with sm90_fwd.varlen_graph_resources(graph), torch.cuda.graph(graph, stream=stream):
            sm90_fwd._retain_for_replay(cu, ws)
            ws.fill_(3)
            out.copy_(ws)
        return graph, weakref.ref(ws), out

    with torch.cuda.stream(stream):
        sm90_fwd._WS_ARENA.pop(sm90_fwd._stream_key(cu.device), None)
    first, old, out = capture(256)
    second, new, other = capture(4096)
    assert old() is not None
    first.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, torch.full_like(out, 3))
    del first
    assert old() is None
    assert new() is not None
    second.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(other, torch.full_like(other, 3))
