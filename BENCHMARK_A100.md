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

Parity vs FLA on the same inputs: max |o diff| = 9.77e-04, max |ht diff| = 2.27e-02 (ht compared after cuLA VK→FLA KV transpose). H=64 long-T `ht` parity remains an open follow-up, so this sampled maximum should not be read as covering that case.

Sanitizer on A100-40GB: compute-sanitizer memcheck 0 errors; racecheck 0 hazards in K1 on full dense, dense tail (`T=15`), and packed varlen tail (`cu_seqlens=[0,15,32,63]`) cases. The two warp-level WAR hazards on `sM_bf16` in `_inv_fwd_subst_16` were fixed with `cute.arch.sync_warp()` after each ldmatrix read before the buffer is overwritten.

Final rebase/offset-fix validation on A100-40GB (`29dbe19`): `23 passed` in `tests/test_kda_prefill_sm80.py` plus `tests/test_kda_flashkda_arch.py`, including the `2^31`-element initial/final state boundary test; memcheck 0 errors and racecheck 0 hazards on full dense, dense tail, and packed varlen tail cases.

Intracard CP comparison is not included: no SM80 CP kernel is shipped (the chunk-parallel prototype in `sm80-kda-c2` was correct but slower than the serial K2 path).

To reproduce on an A100-40GB (requires `flash-linear-attention==0.5.0` for the FLA baseline):

```bash
python benchmarks/bench_kda_sm90_prefill.py --mode both --heads 64
```

This command reproduces the timing tables only: it discards final states and does not run compute-sanitizer. The `ht` parity figures were measured separately with final states enabled, and sanitizer was run on the full dense, dense tail, and packed varlen tail cases listed above.
