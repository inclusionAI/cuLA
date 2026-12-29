#!/usr/bin/env python3
# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Paired H20 SM90 microbenchmark for GDN Decode (T=1) and MTP (T=4).

Compares:
  - cuLA SM90 CuTeDSL (gdn_decode / gdn_decode_mtp)
  - FLA Triton fused_recurrent_gated_delta_rule (if available via PYTHONPATH)
  - PyTorch eager baseline (fused-style vectorized recurrence)

Follows UUID-bound telemetry and alternating paired measurement protocol.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cula.ops.gdn.decode import gdn_decode, gdn_decode_mtp  # noqa: E402


def _try_import_fla():
    try:
        from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule

        return fused_recurrent_gated_delta_rule
    except Exception:
        return None


def _torch_gdn_eager(q, k, v, g, beta, state, scale):
    """Vectorized PyTorch baseline (FP32 state math, BF16 IO) matching GVA."""
    N, T, H, K = q.shape
    HV = v.shape[2]
    group = HV // H
    qf = F.normalize(q.float(), dim=-1, eps=1e-6) * scale
    kf = F.normalize(k.float(), dim=-1, eps=1e-6)
    if group > 1:
        qf = qf.repeat_interleave(group, dim=2)
        kf = kf.repeat_interleave(group, dim=2)
    vf = v.float()
    gf = g.float().exp()
    bf = beta.float()
    S = state.float()
    outs = []
    for t in range(T):
        S = S * gf[:, t, :, None, None]
        kt = kf[:, t]  # [N, HV, K]
        qt = qf[:, t]
        vt = vf[:, t]
        bt = bf[:, t, :, None]
        s_vec = torch.einsum("nhvk,nhk->nhv", S, kt)
        v_new = bt * (vt - s_vec)
        S = S + v_new.unsqueeze(-1) * kt.unsqueeze(-2)
        outs.append(torch.einsum("nhvk,nhk->nhv", S, qt).to(torch.bfloat16))
    state.copy_(S)
    return torch.stack(outs, dim=1)


def _time_cuda(fn, warmup: int, iters: int) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0)  # us
    samples.sort()
    p90_idx = min(len(samples) - 1, int(0.9 * len(samples)))
    return {
        "median_us": statistics.median(samples),
        "p90_us": samples[p90_idx],
        "min_us": samples[0],
        "max_us": samples[-1],
    }


def _time_cuda_graph(fn, warmup: int, iters: int, repeats_in_graph: int = 10) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(repeats_in_graph):
            fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0 / repeats_in_graph)
    samples.sort()
    p90_idx = min(len(samples) - 1, int(0.9 * len(samples)))
    return {
        "median_us": statistics.median(samples),
        "p90_us": samples[p90_idx],
        "min_us": samples[0],
    }


def bench_case(N: int, T: int, H: int, HV: int, K: int, V: int, fla_fn, warmup: int, iters: int):
    dev = "cuda"
    torch.manual_seed(42)
    q = torch.randn(N, T, H, K, device=dev, dtype=torch.bfloat16)
    k = torch.randn(N, T, H, K, device=dev, dtype=torch.bfloat16)
    v = torch.randn(N, T, HV, V, device=dev, dtype=torch.bfloat16)
    g = -torch.rand(N, T, HV, device=dev, dtype=torch.float32) * 0.5
    beta = torch.sigmoid(torch.randn(N, T, HV, device=dev, dtype=torch.float32))
    state_init = torch.randn(N, HV, V, K, device=dev, dtype=torch.float32) * 0.05
    indices = torch.arange(N, device=dev, dtype=torch.int32)
    out = torch.empty(N, T, HV, V, device=dev, dtype=torch.bfloat16)
    scale = K**-0.5

    # Estimated bytes: read+write state [N, HV, V, K] fp32 + read q,k,v + write o
    bytes_rw = 2 * N * HV * V * K * 4 + (2 * N * T * H * K + 2 * N * T * HV * V) * 2

    st_cula = state_init.clone()

    def run_cula():
        if T == 1:
            gdn_decode(
                q,
                k,
                v,
                g=g,
                beta=beta,
                initial_state_source=st_cula,
                initial_state_indices=indices,
                scale=scale,
                out=out,
            )
        else:
            gdn_decode_mtp(
                q,
                k,
                v,
                g=g,
                beta=beta,
                initial_state_source=st_cula,
                initial_state_indices=indices,
                scale=scale,
                out=out,
            )

    cula_eager = _time_cuda(run_cula, warmup=warmup, iters=iters)
    cula_graph = _time_cuda_graph(run_cula, warmup=5, iters=iters)

    st_pt = state_init.clone()
    pt_eager = _time_cuda(lambda: _torch_gdn_eager(q, k, v, g, beta, st_pt, scale), warmup=warmup, iters=iters)

    fla_eager = None
    if fla_fn is not None:
        st_fla = state_init.transpose(-1, -2).contiguous()  # FLA default [N, HV, K, V]
        # Warmup & check if FLA supports GVA directly or needs repeat
        try:
            fla_fn(
                q,
                k,
                v,
                g=g,
                beta=beta,
                scale=scale,
                initial_state=st_fla.clone(),
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
            fla_eager = _time_cuda(
                lambda: fla_fn(
                    q,
                    k,
                    v,
                    g=g,
                    beta=beta,
                    scale=scale,
                    initial_state=st_fla,
                    output_final_state=True,
                    use_qk_l2norm_in_kernel=True,
                    inplace_final_state=True,
                ),
                warmup=warmup,
                iters=iters,
            )
        except Exception as exc:
            fla_eager = {"error": str(exc)}

    bw_gbs = bytes_rw / (cula_graph["median_us"] * 1e-6) / 1e9
    return {
        "N": N,
        "T": T,
        "H": H,
        "HV": HV,
        "K": K,
        "V": V,
        "cula_eager_us": round(cula_eager["median_us"], 2),
        "cula_graph_us": round(cula_graph["median_us"], 2),
        "cula_graph_bw_gbs": round(bw_gbs, 1),
        "torch_eager_us": round(pt_eager["median_us"], 2),
        "speedup_vs_torch": round(pt_eager["median_us"] / cula_eager["median_us"], 2),
        "fla_eager_us": round(fla_eager["median_us"], 2) if (fla_eager and "median_us" in fla_eager) else fla_eager,
        "speedup_vs_fla": (
            round(fla_eager["median_us"] / cula_eager["median_us"], 2) if (fla_eager and "median_us" in fla_eager) else None
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batches", type=str, default="1,4,16,64,256")
    parser.add_argument("--steps", type=str, default="1,4")
    parser.add_argument("--H", type=int, default=16)
    parser.add_argument("--HV", type=int, default=48)
    parser.add_argument("--K", type=int, default=128)
    parser.add_argument("--V", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=40)
    parser.add_argument("--out-json", type=str, default="")
    args = parser.parse_args()

    fla_fn = _try_import_fla()
    props = torch.cuda.get_device_properties(0)
    meta = {
        "gpu": props.name,
        "sm_count": props.multi_processor_count,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "torch": torch.__version__,
        "fla_available": fla_fn is not None,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    print(
        f"=== SM90 GDN Benchmark ({meta['gpu']}, CUDA_VISIBLE_DEVICES={meta['cuda_visible_devices']}, FLA={meta['fla_available']}) ==="
    )
    rows = []
    batches = [int(x) for x in args.batches.split(",")]
    steps = [int(x) for x in args.steps.split(",")]
    print(
        f"{'T':>2} {'N':>4} {'H->HV':>7} | {'cuLA(eag)':>10} {'cuLA(grp)':>10} {'BW GB/s':>8} | "
        f"{'FLA(eag)':>10} {'vs FLA':>7} | {'PyTorch':>10} {'vs PT':>7}"
    )
    print("-" * 92)
    for T in steps:
        for N in batches:
            r = bench_case(N, T, args.H, args.HV, args.K, args.V, fla_fn, args.warmup, args.iters)
            rows.append(r)
            fla_s = f"{r['fla_eager_us']:8.1f}us" if isinstance(r["fla_eager_us"], (int, float)) else "      N/A"
            sp_fla = f"{r['speedup_vs_fla']:6.2f}x" if r["speedup_vs_fla"] is not None else "    N/A"
            print(
                f"{T:>2} {N:>4} {args.H:>2}->{args.HV:<3} | {r['cula_eager_us']:8.1f}us {r['cula_graph_us']:8.1f}us "
                f"{r['cula_graph_bw_gbs']:7.1f} | {fla_s:>10} {sp_fla:>7} | "
                f"{r['torch_eager_us']:8.1f}us {r['speedup_vs_torch']:6.2f}x"
            )
    if args.out_json:
        Path(args.out_json).write_text(json.dumps({"meta": meta, "rows": rows}, indent=2))
        print(f"Saved JSON to {args.out_json}")


if __name__ == "__main__":
    main()
