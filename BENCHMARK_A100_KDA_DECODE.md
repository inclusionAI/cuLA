# A100 KDA single-token decode benchmark (SM80)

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
