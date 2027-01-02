# KDA prefill and training benchmarks (SM80)

> **CUDA:** 13.0 | **PyTorch:** 2.14.1+cu130 | **Triton:** bundled with torch cu130

> FLA baseline: [flash-linear-attention v0.5.0](https://github.com/fla-org/flash-linear-attention/releases/tag/v0.5.0)

These results use cuLA's SM80 CuTe DSL KDA prefill backend (K1+K2, cp.async, K2 V-tiled across 4 CTAs), commit `2e1a7d5` on branch `sm80-support` (merged into `main` via #150, `48a4666`).
Inputs are BF16, `H=64`, `D=128`, `safe_gate=True`, no initial state; 25 warmup iterations and 100 measured iterations aggregated with the IQR mean (same protocol as `BENCHMARK_FLASHKDA_SM90.md`).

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

Parity vs FLA on the same inputs: max |o diff| = 9.77e-04, max |ht diff| = 2.27e-02 (ht compared after cuLA VK→FLA KV transpose). H=64 long-T `ht` parity remains an open follow-up, so this sampled maximum should not be read as covering that case.

Compute Sanitizer found no memcheck errors or racecheck hazards in K1 for full dense, dense tail (`T=15`), and packed varlen tail (`cu_seqlens=[0,15,32,63]`) cases. The two warp-level WAR hazards on `sM_bf16` in `_inv_fwd_subst_16` were fixed with `cute.arch.sync_warp()` after each ldmatrix read before the buffer is overwritten.

Final rebase/offset-fix validation (`29dbe19`): `23 passed` in `tests/test_kda_prefill_sm80.py` plus `tests/test_kda_flashkda_arch.py`, including the `2^31`-element initial/final state boundary test; memcheck 0 errors and racecheck 0 hazards on full dense, dense tail, and packed varlen tail cases.

Intracard CP comparison is not included: no SM80 CP kernel is shipped (the chunk-parallel prototype in `sm80-kda-c2` was correct but slower than the serial K2 path).

Install `flash-linear-attention==0.5.0` for the FLA baseline and run the timing benchmark on a compatible device.

```bash
python benchmarks/bench_kda_sm90_prefill.py --mode both --heads 64
```

This command reproduces the timing tables only: it discards final states and does not run compute-sanitizer. The `ht` parity figures were measured separately with final states enabled, and sanitizer was run on the full dense, dense tail, and packed varlen tail cases listed above.

## GVA Prefill vs FLA (H=64, HV=128)

Grouped-value attention prefill (native SM80 GVA from #165, `HV >= H`, `HV % H == 0`) on
an NVIDIA SM80 (Ampere) GPU, CUDA 13.0, PyTorch 2.14.1+cu130, Triton 3.8.0,
nvidia-cutlass-dsl 4.8.1, FLA v0.5.0, at commit `6b25e4d`. Inputs use BF16 for Q, K, V and g,
and FP32 for beta probabilities, `A_log`, and `dt_bias`; `H=64`, `HV=128`, `D=128`,
`safe_gate=True`, no initial state. Timing uses the same 25 warmup / 100 measured
CUDA-event iterations aggregated by IQR mean as the MHA tables above.

```bash
python benchmarks/bench_kda_sm90_prefill.py --mode both --heads 64 --v-heads 128
```

### Fixed-Length

| B | T | rel_rmse | rel_max | mean_diff | FLA Triton (ms) | cuLA SM80 (ms) | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 0.004631 | 0.009259 | 0.000012 | 1.2552 | 0.9520 | 1.32x |
| 1 | 1024 | 0.004685 | 0.010638 | 0.000012 | 1.2723 | 1.4549 | 0.87x |
| 1 | 4096 | 0.004585 | 0.009901 | 0.000011 | 4.3511 | 5.6728 | 0.77x |
| 1 | 8192 | 0.004713 | 0.009852 | 0.000012 | 8.7434 | 11.3553 | 0.77x |
| 1 | 16384 | 0.004610 | 0.008403 | 0.000011 | 18.0811 | 22.6212 | 0.80x |
| 2 | 512 | 0.004668 | 0.007979 | 0.000012 | 1.2508 | 1.4629 | 0.86x |
| 2 | 1024 | 0.004664 | 0.007576 | 0.000012 | 2.1860 | 2.8808 | 0.76x |
| 2 | 4096 | 0.004711 | 0.009852 | 0.000012 | 8.6457 | 11.3047 | 0.76x |
| 2 | 8192 | 0.004609 | 0.008403 | 0.000011 | 17.4506 | 22.6318 | 0.77x |
| 2 | 16384 | 0.004595 | 0.008658 | 0.000011 | 36.0981 | 45.1366 | 0.80x |

### Variable-Length

| Config | rel_rmse | rel_max | mean_diff | FLA Triton (ms) | cuLA SM80 (ms) | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| uniform 10 seqs, T=4096 | 0.004548 | 0.009901 | 0.000011 | 4.3977 | 5.0912 | 0.86x |
| random 10 seqs, T=4096 | 0.004559 | 0.007426 | 0.000011 | 4.3800 | 5.2530 | 0.83x |
| skewed 10 seqs, T=4096 | 0.004552 | 0.009901 | 0.000011 | 4.4021 | 5.5973 | 0.79x |
| uniform 10 seqs, T=8192 | 0.004696 | 0.009852 | 0.000012 | 8.5098 | 10.0914 | 0.84x |
| random 10 seqs, T=8192 | 0.004694 | 0.009852 | 0.000012 | 8.5947 | 10.3997 | 0.83x |
| skewed 10 seqs, T=8192 | 0.004698 | 0.009852 | 0.000012 | 8.6276 | 10.9248 | 0.79x |
| uniform 10 seqs, T=16384 | 0.004601 | 0.008475 | 0.000011 | 17.6745 | 20.1624 | 0.88x |
| random 10 seqs, T=16384 | 0.004602 | 0.008403 | 0.000011 | 17.6940 | 20.4456 | 0.87x |
| skewed 10 seqs, T=16384 | 0.004599 | 0.008439 | 0.000011 | 17.8999 | 21.5622 | 0.83x |
| uniform 20 seqs, T=4096 | 0.004511 | 0.009901 | 0.000011 | 4.6355 | 5.1505 | 0.90x |
| random 20 seqs, T=4096 | 0.004521 | 0.007426 | 0.000011 | 4.5838 | 5.3235 | 0.86x |
| skewed 20 seqs, T=4096 | 0.004517 | 0.009901 | 0.000011 | 4.5451 | 5.6655 | 0.80x |
| uniform 20 seqs, T=8192 | 0.004676 | 0.009852 | 0.000012 | 8.7310 | 10.1262 | 0.86x |
| random 20 seqs, T=8192 | 0.004680 | 0.009852 | 0.000012 | 8.7576 | 10.3156 | 0.85x |
| skewed 20 seqs, T=8192 | 0.004677 | 0.009852 | 0.000012 | 8.8025 | 11.1110 | 0.79x |
| uniform 20 seqs, T=16384 | 0.004595 | 0.008403 | 0.000011 | 17.5351 | 20.2128 | 0.87x |
| random 20 seqs, T=16384 | 0.004595 | 0.008403 | 0.000011 | 17.6770 | 20.3604 | 0.87x |
| skewed 20 seqs, T=16384 | 0.004589 | 0.008403 | 0.000011 | 17.8359 | 21.5632 | 0.83x |

Across all 28 GVA configs, the arithmetic mean of the per-row speedups is **0.84x** over FLA
(geometric mean **0.84x**; minimum **0.76x**, maximum **1.32x**). GVA prefill is currently
slower than FLA except at `B=1, T=512`; the MHA path (`H=HV=64`) remains faster than FLA as
shown above.

Output parity vs FLA on the same inputs: max `rel_rmse` = 4.713e-03, max `rel_max` = 1.064e-02,
`mean_diff` in 1.1e-05..1.2e-05. Final-state (`ht`) parity is not reported by this timing
script (it discards `ht`).

## Full SM80 chunk KDA training orchestration

`cula.kda.chunk_kda` now runs forward + backward on SM80-family GPUs. The orchestration
routes SM80 to the shared Triton delta-H forward, W/U recompute, and forward/backward
intra kernels, then dispatches the fused WY `dq+kg` primitive to the SM80 CuTe DSL kernel
(`cula/ops/kda/sm80/bwd_wy_dqkg.py`). SM90/SM100 dispatch branches are unchanged; SM80
CP (`cp_context` / forced intracard CP) is explicitly rejected.

### Validation

- pytest: `tests/test_kda_chunk_sm80.py` + `tests/test_kda_chunk_api_compat.py` +
  `tests/test_kda_bwd_wy_dqkg_sm80.py` `70 passed`.
- Coverage: fixed-length `T=64/128`, packed varlen, GVA (`H=1,HV=2`), recompute on/off,
  SM80->Triton dispatch even when `CULA_KDA_BWD_INTRA_BACKEND=cutedsl`, and SM80 CP rejection.

## KDA backward WY dq+kg (`kda_bwd_wy_dqkg_sm80`)

Correctness-first SM80 port (`cula/ops/kda/sm80/bwd_wy_dqkg.py`), one 128-thread CTA per
`(chunk, value-head)`, warp-level `mma.sync.m16n8k16` (64x64 tiles, padded SMEM,
universal copies). Validated against the in-repo Triton/FLA v0.5.0 fused kernel
`cula.kda.chunk_bwd.chunk_kda_bwd_wy_dqkg_fused` (`BT=64`, `K=V=128`, BF16 inputs, FP32
`g`; outputs `dq, dk, dv2, db, dg, dA`).

### Parity vs Triton/FLA reference

Relative L2 error on fixed and packed GVA/varlen cases:

| Case | dq | dk | dv2 | db | dg | dA |
|---|---:|---:|---:|---:|---:|---:|
| fixed MHA `B=1,T=256,H=HV=4` | 0 | 1.6e-8 | 0 | 1.8e-7 | 7.4e-4 | 0 |
| fixed GVA `B=2,T=200,H=2,HV=8` | 0 | 1.6e-8 | 0 | 1.7e-7 | 8.4e-4 | 0 |
| varlen GVA `H=4,HV=16`, cu `[0,73,200,384,400]` | 0 | 1.6e-8 | 0 | 1.8e-7 | 8.3e-4 | 0 |
| fixed GVA `B=1,T=128,H=4,HV=8`, beta BF16 | 0 | 1.6e-8 | 0 | 1.7e-7 | 7.4e-4 | 0 |

The `dg` difference is confined to the last valid token row (the `m_last * dgk` term; `dg`
elsewhere matches to ~1e-8) and is consistent with FP32 `h*dh` accumulation vs the Triton
reference path; well inside the existing `1e-2` backward tolerance.

### Timing (CUDA events, 2 warmups / 8 measured)

| Shape | cuLA SM80 (ms) | Triton reference (ms) | Triton/cuLA |
|---|---:|---:|---:|
| `B=1,T=512,H=HV=4` | 0.1393 | 0.1023 | 0.73x |
| `B=1,T=512,H=HV=8` | 0.1425 | 0.1266 | 0.89x |
| `B=1,T=512,H=4,HV=8` (GVA) | 0.1389 | 0.1249 | 0.90x |

This correctness-first port is currently 1.1x-1.35x slower than the Triton baseline on these
shapes; the simple scalar-cooperative load path is the main follow-up optimization target (no
WGMMA/TMA on SM80).

### Validation

- pytest: `tests/test_kda_bwd_wy_dqkg_sm80.py` `20 passed` (fixed, GVA, ragged
  varlen, partial chunks, zero-length packed sequences, beta BF16/FP32, malformed
  `cu_seqlens`/`chunk_indices` coverage/duplicate/OOB/canonical-order rejection,
  mutated shared metadata caches, cu-only ragged partial chunks, inference-tensor metadata, `.data` mutation
  revalidation, CUDA graph capture rejection, dispatch selector; pure-torch chunk reference).
- compute-sanitizer: memcheck **0 errors**; racecheck **0 hazards** on fixed
  `H=2,HV=2,T=64` and ragged `cu=[0,48,112,128]` GVA cases.
- `ruff check .` / `ruff format --check .` clean; registry surface tests pass.

### Edge-case hardening notes

- `cu_seqlens` values are validated (`start == 0`, `last == T_total`, non-decreasing) before
  any `prepare_chunk_indices` call, so malformed metadata raises `ValueError` instead of a
  CUDA-side indexing error.
- `chunk_indices` coverage is validated against the packed sequence chunk counts: missing,
  duplicate, extra, negative, or out-of-range `(batch, tile)` entries are rejected. Outputs
  are therefore fully written for every valid map (including zero-length sequences).
- Validation runs on every call (no version/weak-reference cache), so `.data`
  mutations, inference tensors, and shared public metadata-cache mutations cannot
  bypass or stale-hit it. Generated fixed metadata and packed maps built from
  `cu_seqlens` are private tensors, never aliases of the shared metadata caches.
  CUDA graph capture is explicitly rejected because validation performs a
  metadata readback.
- Launch compilation, stream lookup, and invocation run under `torch.cuda.device(input_device)`
  to support non-current CUDA devices safely.
