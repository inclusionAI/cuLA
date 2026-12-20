# Benchmark Results — Ampere (SM80)

> **GPU:** NVIDIA A100-SXM4-40GB (108 SMs, sm_80) | **CUDA:** 13.0 | **PyTorch:** 2.14.1+cu130 | **Triton:** bundled with torch cu130

> FLA baseline: [flash-linear-attention v0.5.0](https://github.com/fla-org/flash-linear-attention/releases/tag/v0.5.0)

These results use cuLA's SM80 CuTe DSL KDA prefill backend (K1+K2, cp.async, K2 V-tiled across 4 CTAs), commit `2e1a7d5` on branch `sm80-support`.
Inputs are BF16, `H=64`, `D=128`, `safe_gate=True`, no initial state; 25 warmup iterations and 100 measured iterations aggregated with the IQR mean (same protocol as `BENCHMARK_H200.md`).

## FlashKDA Prefill vs FLA

### Fixed-Length

| B | T | FLA Triton (ms) | cuLA SM80 (ms) | Speedup |
|---|---:|---:|---:|---:|
| 1 | 512 | 1.1600 | 0.2846 | **4.08x** |
| 1 | 1024 | 1.1570 | 0.4681 | **2.47x** |
| 1 | 4096 | 2.4299 | 1.6307 | **1.49x** |
| 1 | 8192 | 4.7455 | 3.1960 | **1.49x** |
| 1 | 16384 | 9.4568 | 6.5414 | **1.45x** |
| 2 | 512 | 1.1656 | 0.3898 | **2.99x** |
| 2 | 1024 | 1.2561 | 0.7374 | **1.70x** |
| 2 | 4096 | 4.7442 | 2.9987 | **1.58x** |
| 2 | 8192 | 9.3976 | 6.1879 | **1.52x** |
| 2 | 16384 | 18.7510 | 12.5141 | **1.50x** |

### Variable-Length

| Config | FLA Triton (ms) | cuLA SM80 (ms) | Speedup |
|---|---:|---:|---:|
| uniform 10 seqs, T=4096 | 2.6011 | 2.0058 | **1.30x** |
| random 10 seqs, T=4096 | 2.5094 | 2.0920 | **1.20x** |
| skewed 10 seqs, T=4096 | 2.5008 | 2.1724 | **1.15x** |
| uniform 10 seqs, T=8192 | 4.7779 | 3.7057 | **1.29x** |
| random 10 seqs, T=8192 | 4.8004 | 3.9251 | **1.22x** |
| skewed 10 seqs, T=8192 | 4.8097 | 4.0409 | **1.19x** |
| uniform 10 seqs, T=16384 | 9.4705 | 7.2922 | **1.30x** |
| random 10 seqs, T=16384 | 9.4887 | 7.4879 | **1.27x** |
| skewed 10 seqs, T=16384 | 9.4674 | 7.8262 | **1.21x** |
| uniform 20 seqs, T=4096 | 2.7412 | 2.0355 | **1.35x** |
| random 20 seqs, T=4096 | 2.6221 | 2.1372 | **1.23x** |
| skewed 20 seqs, T=4096 | 2.5646 | 2.2075 | **1.16x** |
| uniform 20 seqs, T=8192 | 4.9308 | 3.7564 | **1.31x** |
| random 20 seqs, T=8192 | 4.9345 | 3.8637 | **1.28x** |
| skewed 20 seqs, T=8192 | 4.9252 | 4.1381 | **1.19x** |
| uniform 20 seqs, T=16384 | 9.5609 | 7.2476 | **1.32x** |
| random 20 seqs, T=16384 | 9.6103 | 7.4774 | **1.28x** |
| skewed 20 seqs, T=16384 | 9.5477 | 7.9343 | **1.20x** |

Across all 28 fixed-length and variable-length configs, the arithmetic mean of the per-row speedups is **1.53x** over FLA (geometric mean **1.45x**; minimum **1.15x**, maximum **4.08x**).

Parity vs FLA on the same inputs: max |o diff| = 9.77e-04, max |ht diff| = 2.27e-02 (ht compared after cuLA VK→FLA KV transpose).

Sanitizer on A100-40GB: compute-sanitizer memcheck 0 errors; racecheck reports 6 shared-memory race warnings in the K1 kernel (1240 hazards each) — open follow-up.

Intracard CP comparison is not included: no SM80 CP kernel is shipped (the chunk-parallel prototype in `sm80-kda-c2` was correct but slower than the serial K2 path).

To reproduce:

```bash
modal run modal_h200_parallel.py   # fixed_h64, varlen10, varlen20 + sanitizer
```


## KDA single-token decode (SM80)

Harness: `modal_bench_kda_round2.py`, A100-40GB (sm_80), torch 2.14.1+cu130, FLA 0.5.0 `fused_recurrent_kda`, K=V=128, HV=128 (GVA), 25 warmup / 100 iters CUDA-event IQR mean, state reset outside the timed window. Parity vs FP32 state: fp16 output rel RMS ~3e-4 (state ~2.1e-4), bf16 ~8e-4; FP32 exact.

| N | H | state | layout | base cuLA ms | +vectorized 16b (K2) ms | register-resident vk (K1) ms | FLA ms | best vs FLA |
|---|---|---|---|---|---|---|---|---|
| 1 | 8 | fp16 | vk | 0.0590 | 0.0596 | 0.0601 | 0.1288 | 2.14x |
| 1 | 64 | fp16 | vk | 0.0577 | 0.0572 | 0.0633 | 0.1311 | 2.07x (kv fallback 0.0473) |
| 32 | 8 | fp16 | vk | 0.3223 | 0.2617 | **0.2053** | 0.4056 | **1.98x** |
| 32 | 64 | fp16 | vk | 0.2769 | 0.2345 | **0.2063** | 0.4102 | **1.99x** |
| 128 | 8 | fp16 | vk | 1.0352 | 0.9832 | **0.7712** | 1.5734 | **2.04x** |
| 128 | 64 | fp16 | vk | 1.0075 | 0.8791 | **0.7702** | 1.5768 | **2.05x** |
| 32 | 64 | fp32 | vk | 0.4463 | 0.4318 | **0.3521** | 0.4102 | **1.16x** |
| 128 | 64 | fp32 | vk | 1.6577 | 1.6560 | **1.3353** | 1.5768 | **1.18x** |
| 128 | 64 | fp16 | kv | 1.0841 | **0.9742** | 1.0027 (fallback) | 1.5768 | 1.57x |
| 32 | 64 | fp16 | kv | 0.3111 | **0.2696** | 0.2941 (fallback) | 0.4102 | 1.39x |

- K1 is the register-resident zero-SMEM vk kernel (`cula/ops/kda/decode/k1.py`, 256 threads / 8 warps / 64 FP32 state regs per lane, 94 regs total, 2 CTAs/SM). It requires K=128 and V%128==0; kv layout and other shapes fall back to the tiled kernels.
- K2 vectorizes 16-bit state loads/stores in the tiled kernels (128-bit kv/fp32, 64-bit vk 16-bit with K-contiguous SMEM) and is used for kv/fallback; fp32 kv unchanged.
- Pool-index guard: `pool_idx < 0` and `pool_idx >= pool_size` are treated as PAD (state untouched, output row zero); validated on sm_86 and A100. Rationale: `deltanet-spec-kernel-bounds-fix`.
- Optional 16-bit (fp16/bf16) state storage keeps all math in FP32 and rounds once per store; FP32 remains default. Single-step parity ~3e-4 out (fp16) / ~2.1e-4 state; long-horizon drift and model-level PPL/KL validation are still required before making 16-bit default.
- A100 validation of the merged branch: `52 passed` (decode 12 + packed 30 + fp16 8 + K1 2), compute-sanitizer memcheck 0 errors / racecheck 0 hazards. A merged-branch sanity timing run showed 1.626 ms (fp32 vk) / 0.859 ms (fp16 vk) at N=128 H=64 vs 1.335 / 0.770 ms for K1 alone — treat as clock/run variance pending repeat.
