#!/usr/bin/env python3
# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""End-to-End 30-Layer Qwen4-35B-A3B GDN Production Serving Benchmark (Hopper SM90).

Models all 30 real GDN layers of Qwen4-35B-A3B (H=16, HV=48, K=V=128, W_conv=4,
RMSNormGated) with distinct per-layer state pools in HBM (preventing artificial L2
state reuse across layers) and zero-copy strided ``in_proj_qkvz`` buffers.

Evaluates TP=1 (HV=48), TP=2 (HV=24), TP=4 (HV=12), TP=8 (HV=6) across FP32 and BF16
state pools on three real production serving pipelines (CUDA Graph median):
  1. Standard Decode (T=1, 30 layers):
       30x cuLA ``gdn_conv_decode_mtp_gated_norm`` (4-warp split, strided qkv/z)
       vs 30x (Conv1d + FLA ``fused_recurrent_gated_delta_rule`` + RMSNormGated)
  2. MTP Decode / Verify (T=4, 30 layers):
       30x cuLA ``gdn_conv_decode_mtp_gated_norm`` (WY-TC, strided qkv/z)
       vs 30x (Conv1d + FLA ``fused_recurrent_gated_delta_rule`` + RMSNormGated)
  3. Speculative Decode Verify + Commit (T=4, 30 layers):
       30x cuLA ``gdn_conv_decode_mtp_kvbuffer`` (XOR-swizzled FusedKVB-TC, RO)
       + 1x ``gdn_flush_kvbuffer_all_layers`` (single kernel across all 30 layers)
       vs 30x (Conv1d + FLA ``fused_recurrent_gated_delta_rule``)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cula.ops.gdn.decode import (  # noqa: E402
    gdn_conv_decode_mtp_gated_norm,
    gdn_conv_decode_mtp_kvbuffer,
    gdn_flush_kvbuffer_all_layers,
)


def _try_import_fla():
    try:
        from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule

        return fused_recurrent_gated_delta_rule
    except Exception:
        return None


def _pytorch_conv_fla_gnorm_layer(
    fla_gdn,
    qkvz,
    cw,
    cb,
    cs,
    g,
    beta,
    st_kv,
    nw,
    N,
    T,
    H,
    HV,
    K,
    V,
    scale,
    apply_gnorm: bool,
):
    """Unfused reference stack: slice qkv/z -> Conv1d+SiLU -> FLA GDN -> RMSNormGated."""
    D = 2 * H * K + HV * V
    mixed_qkv = qkvz[:, :D]
    x = mixed_qkv.view(N, T, D).transpose(1, 2)
    x_full = torch.cat([cs.to(x.dtype), x], dim=-1)
    cs.copy_(x_full[..., -3:].float())
    y = F.conv1d(x_full.float(), cw.unsqueeze(1), cb, groups=D)
    y = F.silu(y).to(torch.bfloat16).transpose(1, 2).contiguous()
    qk_dim = H * K
    q = y[..., :qk_dim].view(N, T, H, K).contiguous()
    k = y[..., qk_dim : 2 * qk_dim].view(N, T, H, K).contiguous()
    v = y[..., 2 * qk_dim :].view(N, T, HV, V).contiguous()
    o, _ = fla_gdn(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=st_kv,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        inplace_final_state=True,
    )
    if apply_gnorm:
        z = qkvz[:, D:].view(N, T, HV, V)
        of = o.float()
        rms = torch.rsqrt((of * of).mean(dim=-1, keepdim=True) + 1e-6)
        o = (of * rms * nw * F.silu(z.float())).to(torch.bfloat16)
    return o


def _time_graph_us(fn, warmup: int, iters: int) -> float:
    for _ in range(max(warmup, 3)):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        graph.replay()
        e.record()
        torch.cuda.synchronize()
        samples.append(s.elapsed_time(e) * 1000.0)
    return statistics.median(samples)


def run_benchmark(args):
    fla_gdn = _try_import_fla()
    dev = "cuda"
    L = args.layers
    K, V = 128, 128
    scale = K**-0.5

    results = []
    print(f"=== Qwen4-35B-A3B {L}-Layer End-to-End GDN Serving Benchmark (CUDA Graph) ===")
    print(f"Device: {torch.cuda.get_device_name(0)} | FLA available: {fla_gdn is not None}")

    for dtype_name in args.state_dtypes:
        st_dtype = torch.float32 if dtype_name == "fp32" else torch.bfloat16
        for tp in args.tps:
            H = 16 // tp
            HV = 48 // tp
            D = 2 * H * K + HV * V
            qkvz_dim = D + HV * V
            print(f"\n--- TP={tp} (H={H}, HV={HV}, K=V=128) | state_dtype={dtype_name} | {L} GDN layers ---")
            print(
                f"{'N':>4} | {'T=1 cuLA':>9} {'T=1 FLA':>9} {'T1x':>6} | "
                f"{'T=4 cuLA':>9} {'T=4 FLA':>9} {'T4x':>6} | "
                f"{'SpecVer':>9} {'Flush30':>8} {'SpecTot':>9} {'SpecX':>6}"
            )
            print("-" * 108)

            for N in args.batches:
                torch.manual_seed(1234 + tp * 100 + N)
                idx = torch.arange(N, device=dev, dtype=torch.int32)
                accept = torch.full((N,), 4, device=dev, dtype=torch.int32)

                # Allocate L distinct per-layer pools in HBM for realistic memory traffic.
                ssm_pool = torch.randn(L, N, HV, V, K, device=dev, dtype=st_dtype) * 0.05
                conv_pool = torch.randn(L, N, D, 3, device=dev, dtype=torch.float32) * 0.2
                cw_all = torch.randn(L, D, 4, device=dev, dtype=torch.float32) * 0.2
                cb_all = torch.randn(L, D, device=dev, dtype=torch.float32) * 0.1
                nw_all = torch.ones(L, V, device=dev, dtype=torch.float32)

                # --- 1. T=1 Standard Decode (30 layers) ---
                def _run_t1():
                    qkvz1 = (torch.randn(L, N, qkvz_dim, device=dev) * 0.4).to(torch.bfloat16)
                    g1 = -torch.rand(L, N, 1, HV, device=dev, dtype=torch.float32) * 0.4
                    b1 = torch.sigmoid(torch.randn(L, N, 1, HV, device=dev, dtype=torch.float32))
                    o1 = torch.empty(L, N, 1, HV, V, device=dev, dtype=torch.bfloat16)

                    def _cula_t1():
                        for l in range(L):
                            qkv_view = qkvz1[l, :, :D]
                            z_view = qkvz1[l, :, D:].view(N, 1, HV, V)
                            gdn_conv_decode_mtp_gated_norm(
                                qkv_view,
                                cw_all[l],
                                cb_all[l],
                                conv_pool[l],
                                idx,
                                z=z_view,
                                norm_weight=nw_all[l],
                                g=g1[l],
                                beta=b1[l],
                                ssm_states=ssm_pool[l],
                                cache_indices=idx,
                                disable_conv_state_update=False,
                                disable_state_update=False,
                                scale=scale,
                                T=1,
                                num_q_heads=H,
                                num_v_heads=HV,
                                head_k_dim=K,
                                head_v_dim=V,
                                out=o1[l],
                            )

                    t1_cula = _time_graph_us(_cula_t1, args.warmup, args.iters)

                    t1_fla = None
                    if fla_gdn is not None:
                        # Reuse ssm_pool transposed shape [L, N, HV, K, V] in-place (same bytes).
                        ssm_fla = ssm_pool.view(L, N, HV, K, V)

                        def _fla_t1():
                            for l in range(L):
                                _pytorch_conv_fla_gnorm_layer(
                                    fla_gdn,
                                    qkvz1[l],
                                    cw_all[l],
                                    cb_all[l],
                                    conv_pool[l],
                                    g1[l],
                                    b1[l],
                                    ssm_fla[l],
                                    nw_all[l],
                                    N,
                                    1,
                                    H,
                                    HV,
                                    K,
                                    V,
                                    scale,
                                    apply_gnorm=True,
                                )

                        t1_fla = _time_graph_us(_fla_t1, args.warmup, args.iters)
                    return t1_cula, t1_fla

                t1_cula_us, t1_fla_us = _run_t1()

                # --- 2. T=4 MTP Decode + Gated RMSNorm (30 layers) ---
                T = 4
                qkvz4 = (torch.randn(L, N * T, qkvz_dim, device=dev) * 0.4).to(torch.bfloat16)
                g4 = -torch.rand(L, N, T, HV, device=dev, dtype=torch.float32) * 0.4
                b4 = torch.sigmoid(torch.randn(L, N, T, HV, device=dev, dtype=torch.float32))
                o4 = torch.empty(L, N, T, HV, V, device=dev, dtype=torch.bfloat16)

                def _cula_t4():
                    for l in range(L):
                        qkv_view = qkvz4[l, :, :D]
                        z_view = qkvz4[l, :, D:].view(N, T, HV, V)
                        gdn_conv_decode_mtp_gated_norm(
                            qkv_view,
                            cw_all[l],
                            cb_all[l],
                            conv_pool[l],
                            idx,
                            z=z_view,
                            norm_weight=nw_all[l],
                            g=g4[l],
                            beta=b4[l],
                            ssm_states=ssm_pool[l],
                            cache_indices=idx,
                            disable_conv_state_update=False,
                            disable_state_update=False,
                            scale=scale,
                            T=T,
                            num_q_heads=H,
                            num_v_heads=HV,
                            head_k_dim=K,
                            head_v_dim=V,
                            out=o4[l],
                        )

                t4_cula_us = _time_graph_us(_cula_t4, args.warmup, args.iters)

                t4_fla_us = None
                t4_fla_nognorm_us = None
                if fla_gdn is not None:
                    ssm_fla = ssm_pool.view(L, N, HV, K, V)

                    def _fla_t4():
                        for l in range(L):
                            _pytorch_conv_fla_gnorm_layer(
                                fla_gdn,
                                qkvz4[l],
                                cw_all[l],
                                cb_all[l],
                                conv_pool[l],
                                g4[l],
                                b4[l],
                                ssm_fla[l],
                                nw_all[l],
                                N,
                                T,
                                H,
                                HV,
                                K,
                                V,
                                scale,
                                apply_gnorm=True,
                            )

                    t4_fla_us = _time_graph_us(_fla_t4, args.warmup, args.iters)

                    def _fla_t4_nognorm():
                        for l in range(L):
                            _pytorch_conv_fla_gnorm_layer(
                                fla_gdn,
                                qkvz4[l],
                                cw_all[l],
                                cb_all[l],
                                conv_pool[l],
                                g4[l],
                                b4[l],
                                ssm_fla[l],
                                nw_all[l],
                                N,
                                T,
                                H,
                                HV,
                                K,
                                V,
                                scale,
                                apply_gnorm=False,
                            )

                    t4_fla_nognorm_us = _time_graph_us(_fla_t4_nognorm, args.warmup, args.iters)

                # --- 3. T=4 Speculative Decode Verify (30x FusedKVB-TC RO) + 1x 30-Layer Flush ---
                d_buf = torch.empty(L, N, T, HV, V, device=dev, dtype=torch.float32)
                k_buf = torch.empty(L, N, T, HV, K, device=dev, dtype=torch.float32)
                g_buf = torch.empty(L, N, T, HV, device=dev, dtype=torch.float32)

                def _cula_spec_verify():
                    for l in range(L):
                        gdn_conv_decode_mtp_kvbuffer(
                            qkvz4[l, :, :D],
                            cw_all[l],
                            cb_all[l],
                            conv_pool[l],
                            idx,
                            g=g4[l],
                            beta=b4[l],
                            ssm_states=ssm_pool[l],
                            cache_indices=idx,
                            disable_conv_state_update=True,
                            disable_state_update=True,
                            d_buffer=d_buf[l],
                            k_buffer=k_buf[l],
                            g_buffer=g_buf[l],
                            scale=scale,
                            T=T,
                            num_q_heads=H,
                            num_v_heads=HV,
                            head_k_dim=K,
                            head_v_dim=V,
                            out=o4[l],
                        )

                spec_ver_us = _time_graph_us(_cula_spec_verify, args.warmup, args.iters)

                def _cula_spec_flush():
                    gdn_flush_kvbuffer_all_layers(ssm_pool, idx, d_buf, k_buf, g_buf, accept)

                spec_flush_us = _time_graph_us(_cula_spec_flush, args.warmup, args.iters)
                spec_tot_us = spec_ver_us + spec_flush_us

                t1_spd = (t1_fla_us / t1_cula_us) if t1_fla_us else 0.0
                t4_spd = (t4_fla_us / t4_cula_us) if t4_fla_us else 0.0
                spec_spd = (t4_fla_nognorm_us / spec_tot_us) if t4_fla_nognorm_us else 0.0

                print(
                    f"{N:4d} | {t1_cula_us / 1000:7.2f}ms {t1_fla_us / 1000 if t1_fla_us else 0:7.2f}ms {t1_spd:5.2f}x | "
                    f"{t4_cula_us / 1000:7.2f}ms {t4_fla_us / 1000 if t4_fla_us else 0:7.2f}ms {t4_spd:5.2f}x | "
                    f"{spec_ver_us / 1000:7.2f}ms {spec_flush_us / 1000:6.2f}ms {spec_tot_us / 1000:7.2f}ms {spec_spd:5.2f}x"
                )
                results.append(
                    dict(
                        layers=L,
                        state_dtype=dtype_name,
                        tp=tp,
                        H=H,
                        HV=HV,
                        K=K,
                        V=V,
                        N=N,
                        t1_cula_us=round(t1_cula_us, 2),
                        t1_fla_us=round(t1_fla_us, 2) if t1_fla_us else None,
                        t1_speedup=round(t1_spd, 3) if t1_fla_us else None,
                        t4_cula_us=round(t4_cula_us, 2),
                        t4_fla_us=round(t4_fla_us, 2) if t4_fla_us else None,
                        t4_speedup=round(t4_spd, 3) if t4_fla_us else None,
                        t4_fla_nognorm_us=round(t4_fla_nognorm_us, 2) if t4_fla_nognorm_us else None,
                        spec_verify_us=round(spec_ver_us, 2),
                        spec_flush30_us=round(spec_flush_us, 2),
                        spec_total_us=round(spec_tot_us, 2),
                        spec_speedup=round(spec_spd, 3) if t4_fla_nognorm_us else None,
                    )
                )
                gc.collect()
                torch.cuda.empty_cache()

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "meta": {
                "device": torch.cuda.get_device_name(0),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                "torch_version": torch.__version__,
                "layers": L,
                "fla_available": fla_gdn is not None,
            },
            "results": results,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved JSON to {out_path}")


def main():
    p = argparse.ArgumentParser(description="30-Layer Qwen4-35B-A3B End-to-End GDN Serving Benchmark")
    p.add_argument("--layers", type=int, default=30)
    p.add_argument("--tps", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--batches", type=int, nargs="+", default=[1, 4, 16, 64, 256])
    p.add_argument("--state-dtypes", type=str, nargs="+", default=["fp32", "bf16"])
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--json-out", type=str, default="")
    args = p.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
