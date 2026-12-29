#!/usr/bin/env python3
# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Paired H20 SM90 End-to-End Microbenchmark: Fused Conv1d (W=4) + GDN Decode & MTP.

Compares:
  1. Fused cuLA SM90 ``gdn_conv_decode_mtp_verify`` (single kernel: Conv1d + SiLU + L2Norm + GDN)
  2. Fused cuLA SM90 ``gdn_conv_decode_mtp_kvbuffer`` (single kernel: Conv1d + GDN KVBuffer)
  3. Unfused baseline: standalone PyTorch depthwise ``causal_conv1d`` + FLA ``fused_recurrent_gated_delta_rule``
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

from cula.ops.gdn.decode import (  # noqa: E402
    gdn_conv_decode_mtp_kvbuffer,
    gdn_conv_decode_mtp_verify,
    gdn_decode,
    gdn_decode_mtp,
)


def _try_imports():
    fla_gdn = None
    try:
        from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule

        fla_gdn = fused_recurrent_gated_delta_rule
    except Exception:
        pass
    return fla_gdn


def _standalone_causal_conv1d(mixed_qkv, conv_weight, conv_bias, conv_state, N, T, H, HV, K, V):
    """Standalone PyTorch depthwise causal conv1d(W=4) + SiLU + split Q/K/V."""
    D = mixed_qkv.shape[1]
    x = mixed_qkv.view(N, T, D).transpose(1, 2)  # [N, D, T]
    x_full = torch.cat([conv_state.to(x.dtype), x], dim=-1)  # [N, D, 3+T]
    conv_state.copy_(x_full[..., -3:].float())
    y = F.conv1d(x_full.float(), conv_weight.unsqueeze(1), conv_bias, groups=D)
    y = F.silu(y).to(torch.bfloat16).transpose(1, 2).contiguous()  # [N, T, D]
    qk_dim = H * K
    q = y[..., :qk_dim].view(N, T, H, K).contiguous()
    k = y[..., qk_dim : 2 * qk_dim].view(N, T, H, K).contiguous()
    v = y[..., 2 * qk_dim :].view(N, T, HV, V).contiguous()
    return q, k, v


def _time_cuda_graph(fn, warmup: int, iters: int) -> float:
    for _ in range(max(warmup, 3)):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        torch.cuda.synchronize()
        samples.append(s.elapsed_time(e) * 1000.0)
    return statistics.median(samples)


def _time_cuda(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        samples.append(s.elapsed_time(e) * 1000.0)
    return statistics.median(samples)


def bench_gdn_suite(batches, steps, H, HV, K, V, fla_gdn, warmup, iters, use_graph: bool = False):
    timer = _time_cuda_graph if use_graph else _time_cuda
    mode_tag = "CUDA Graph" if use_graph else "Eager"
    rows = []
    D = 2 * H * K + HV * V
    scale = K**-0.5
    print(f"\n=== 1. GDN Recurrent & Fused Conv1d(W=4) + MTP [{mode_tag}] (H={H}, HV={HV}, K={K}, V={V}) ===")
    print(
        f"{'T':>2} {'N':>4} | {'Rec cuLA':>9} {'FLA Rec':>9} {'vs FLA':>7} | "
        f"{'FusedConv':>9} {'FusedKVB':>9} {'Conv+FLA':>9} {'Fused vs':>8}"
    )
    print("-" * 88)
    for T in steps:
        for N in batches:
            torch.manual_seed(42)
            dev = "cuda"
            q = torch.randn(N, T, H, K, device=dev, dtype=torch.bfloat16)
            k = torch.randn(N, T, H, K, device=dev, dtype=torch.bfloat16)
            v = torch.randn(N, T, HV, V, device=dev, dtype=torch.bfloat16)
            g = -torch.rand(N, T, HV, device=dev, dtype=torch.float32) * 0.5
            beta = torch.sigmoid(torch.randn(N, T, HV, device=dev, dtype=torch.float32))
            st_init = torch.randn(N, HV, V, K, device=dev, dtype=torch.float32) * 0.05
            idx = torch.arange(N, device=dev, dtype=torch.int32)
            out = torch.empty(N, T, HV, V, device=dev, dtype=torch.bfloat16)

            mixed_qkv = (torch.randn(N * T, D, device=dev) * 0.5).to(torch.bfloat16)
            cw = torch.randn(D, 4, device=dev) * 0.3
            cb = torch.randn(D, device=dev) * 0.1
            cs = torch.randn(N, D, 3, device=dev) * 0.3

            st_rec = st_init.clone()
            rec_us = timer(
                lambda: (
                    gdn_decode(
                        q, k, v, g=g, beta=beta, initial_state_source=st_rec, initial_state_indices=idx, scale=scale, out=out
                    )
                    if T == 1
                    else gdn_decode_mtp(
                        q, k, v, g=g, beta=beta, initial_state_source=st_rec, initial_state_indices=idx, scale=scale, out=out
                    )
                ),
                warmup,
                iters,
            )

            st_fc = st_init.clone()
            cs_fc = cs.clone()
            fused_conv_us = timer(
                lambda: gdn_conv_decode_mtp_verify(
                    mixed_qkv,
                    cw,
                    cb,
                    cs_fc,
                    idx,
                    g=g,
                    beta=beta,
                    ssm_states=st_fc,
                    cache_indices=idx,
                    disable_state_update=False,
                    scale=scale,
                    T=T,
                    num_q_heads=H,
                    num_v_heads=HV,
                    head_k_dim=K,
                    head_v_dim=V,
                    out=out,
                ),
                warmup,
                iters,
            )

            st_kvb = st_init.clone()
            cs_kvb = cs.clone()
            d_buf = torch.empty(N, T, HV, V, device=dev, dtype=torch.float32)
            k_buf = torch.empty(N, T, HV, K, device=dev, dtype=torch.float32)
            g_buf = torch.empty(N, T, HV, device=dev, dtype=torch.float32)
            fused_kvb_us = timer(
                lambda: gdn_conv_decode_mtp_kvbuffer(
                    mixed_qkv,
                    cw,
                    cb,
                    cs_kvb,
                    idx,
                    g=g,
                    beta=beta,
                    ssm_states=st_kvb,
                    cache_indices=idx,
                    disable_state_update=True,
                    d_buffer=d_buf,
                    k_buffer=k_buf,
                    g_buffer=g_buf,
                    scale=scale,
                    T=T,
                    num_q_heads=H,
                    num_v_heads=HV,
                    head_k_dim=K,
                    head_v_dim=V,
                    out=out,
                ),
                warmup,
                iters,
            )

            fla_rec_us = None
            unfused_conv_fla_us = None
            if fla_gdn is not None:
                st_fla = st_init.transpose(-1, -2).contiguous()
                fla_rec_us = timer(
                    lambda: fla_gdn(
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
                    warmup,
                    iters,
                )
                cs_un = cs.clone()
                st_fla2 = st_init.transpose(-1, -2).contiguous()

                def _run_unfused():
                    qq, kk, vv = _standalone_causal_conv1d(mixed_qkv, cw, cb, cs_un, N, T, H, HV, K, V)
                    return fla_gdn(
                        qq,
                        kk,
                        vv,
                        g=g,
                        beta=beta,
                        scale=scale,
                        initial_state=st_fla2,
                        output_final_state=True,
                        use_qk_l2norm_in_kernel=True,
                        inplace_final_state=True,
                    )

                unfused_conv_fla_us = timer(_run_unfused, warmup, iters)

            sp_rec = fla_rec_us / rec_us if fla_rec_us else None
            sp_fused = unfused_conv_fla_us / fused_conv_us if unfused_conv_fla_us else None
            rows.append(
                dict(
                    T=T,
                    N=N,
                    rec_cula_us=round(rec_us, 2),
                    fla_rec_us=round(fla_rec_us, 2) if fla_rec_us else None,
                    rec_speedup_vs_fla=round(sp_rec, 2) if sp_rec else None,
                    fused_conv_us=round(fused_conv_us, 2),
                    fused_kvb_us=round(fused_kvb_us, 2),
                    unfused_conv_fla_us=round(unfused_conv_fla_us, 2) if unfused_conv_fla_us else None,
                    fused_speedup_vs_conv_fla=round(sp_fused, 2) if sp_fused else None,
                )
            )
            print(
                f"{T:>2} {N:>4} | {rec_us:7.1f}us {fla_rec_us or 0:7.1f}us {sp_rec or 0:6.2f}x | "
                f"{fused_conv_us:7.1f}us {fused_kvb_us:7.1f}us {unfused_conv_fla_us or 0:7.1f}us {sp_fused or 0:7.2f}x"
            )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batches", type=str, default="1,4,16,64,256")
    parser.add_argument("--steps", type=str, default="1,4")
    parser.add_argument("--H", type=int, default=16)
    parser.add_argument("--HV", type=int, default=48)
    parser.add_argument("--K", type=int, default=128)
    parser.add_argument("--V", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--out-json", type=str, default="")
    args = parser.parse_args()

    fla_gdn = _try_imports()
    batches = [int(x) for x in args.batches.split(",")]
    steps = [int(x) for x in args.steps.split(",")]
    props = torch.cuda.get_device_properties(0)
    print(
        f"GPU: {props.name} (SM={props.multi_processor_count}), CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}"
    )
    gdn_rows = bench_gdn_suite(
        batches, steps, args.H, args.HV, args.K, args.V, fla_gdn, args.warmup, args.iters, use_graph=args.cuda_graph
    )

    if args.out_json:
        payload = dict(
            meta=dict(
                gpu=props.name,
                sm_count=props.multi_processor_count,
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                torch=torch.__version__,
                timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
            ),
            gdn=gdn_rows,
        )
        Path(args.out_json).write_text(json.dumps(payload, indent=2))
        print(f"\nSaved JSON to {args.out_json}")


if __name__ == "__main__":
    main()
