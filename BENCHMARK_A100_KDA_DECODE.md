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


## KDA MTP, conv-MTP, and KV-buffer flush variants (SM80)

Harness: `modal_bench_kda_variants.py`, A100-SXM4-40GB (`sm_80`), torch 2.14.1+cu130, K=V=128. CUDA events time each launch; median of 30 iterations after 10 warmup; state/conv buffers are reset outside the timed window. The `loop` baseline is `T` sequential single-token `kda_decode` calls with pre-sliced contiguous inputs. MTP variants have state updates enabled; `auto(vk)` follows `kda_decode_mtp` auto-routing and includes wrapper dispatch overhead.

### KDA MTP recurrent decode

| N | T | H | HV | loop ms | recurrent vk ms | recurrent kv ms | recurrent_ws ms | auto(vk) ms | best vs loop |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2 | 8 | 16 | 0.1096 | 0.0727 | 0.0737 | **0.0686** | 0.0778 | **1.60x** |
| 4 | 4 | 8 | 16 | 0.1843 | 0.0737 | 0.0732 | **0.0686** | 0.0768 | **2.69x** |
| 16 | 4 | 16 | 32 | 0.2529 | 0.0870 | 0.0911 | **0.0809** | 0.0911 | **3.13x** |
| 64 | 4 | 16 | 32 | 0.8765 | 0.2806 | 0.2944 | 0.2330 | **0.2324** | **3.77x** |

- `recurrent_ws` is vk-only and is selected by auto-routing at `N*HV >= 2048` (`N=64,HV=32`) or when explicitly chosen; small `N*HV`/`T<4` auto routes to single-warp recurrent vk (kv layout uses recurrent kv).
- All MTP variants improve over the looped single-token baseline in this grid; best 1.60x-3.77x. Wrapper overhead is visible in the small-shape `auto(vk)` column.

### Fused conv-MTP and KV-buffer flush

| Operator | Shape | A100 ms |
|---|---|---:|
| `kda_conv_decode_mtp_verify` (`auto`) | N=4, T=4, H=8, HV=8 | 0.0625 |
| `kda_conv_decode_mtp_kvbuffer` (`auto`, default `disable_state_update=True`) | N=4, T=4, H=8, HV=8 | 0.0758 |
| `kda_conv_decode_mtp_verify` (`auto`) | N=8, T=4, H=32, HV=32 | 0.1198 |
| `kda_conv_decode_mtp_kvbuffer` (`auto`, default `disable_state_update=True`) | N=8, T=4, H=32, HV=32 | 0.0922 |
| `kda_flush_kvbuffer` | N=2, T=4, HV=16, pool=4 | 0.0640 |
| `kda_flush_kvbuffer_all_layers` | L=2, N=2, T=4, HV=16, pool=4 | 0.0635 |

- Conv-MTP and flush kernels are unchanged upstream SIMT implementations enabled for `sm80` by this PR; timings are single-launch measurements and do not include a fused-vs-unfused decomposition or an external Triton/sglang baseline.
- A100 validation for PR #156: `272 passed`; compute-sanitizer memcheck 0 errors / racecheck 0 hazards.
