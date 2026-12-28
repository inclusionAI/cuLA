# NVSHMEM CP=4 optimized state assembly

## Historical goals and status

This follow-up starts from the stable world-size-four NVSHMEM bootstrap in commit `59a245e` and targets the CP preprocessing boundary used by cuLA KDA.

| Goal | Status |
| :--- | :--- |
| Exact forward and backward agreement with FLA CP | Pass |
| Stable across fresh four-process launches | Pass |
| Lower full cuLA forward latency with NVSHMEM than with FLA CP preprocessing (rank-max median) | Pass |
| At least 20% faster | Not met |
| Integrated Megatron production result | Out of scope for this cuLA experiment |

The result is an opt-in CP=4 research path. This table records the implementation before the synchronization repair in `f989099d182fd74f3cfd839dc0f9583a6954e7b9`. Full Megatron training iterations and the 256K production shape are outside this experiment.

## Historical optimization and current opt-in

The historical eager-mode optimization introduced four changes:

1. Each rank writes its local affine recurrence state directly into NVSHMEM symmetric memory.
2. A single NVSHMEM barrier establishes publication and visibility before peer reads.
3. Ranks with multiple predecessors read the remote symmetric states directly and fuse the recurrence assembly into one Triton kernel, eliminating peer-copy staging and a second local merge pass.
4. Communication and merge run on the producer's current CUDA stream, avoiding the extra stream event handoff for this serialized boundary.

The current opt-in uses the following exported environment settings. The repair also adds completion ordering as described below:

```bash
export CUDA_DEVICE_MAX_CONNECTIONS=2
export NVSHMEM_DISABLE_CUDA_VMM=1
export NVSHMEM_SYMMETRIC_SIZE=256M
export NVSHMEM_IB_ENABLE=0
export CULA_CP_OVERLAP=1
export CULA_CP_COMM_BACKEND=nvshmem
export CULA_CP_ALLOW_FALLBACK=0
export CULA_CP_COMM_USE_CURRENT_STREAM=1
export CULA_CP_NVSHMEM_DIRECT_STORE_CONN1_ONLY=0
export CULA_CP_NVSHMEM_FUSED_REMOTE_MERGE=1
export CULA_CP_NVSHMEM_READY_WAIT=0
```

The optimized remote merge is restricted to eager execution, one global sequence, non-transposed state layout, and world size at most four. Other configurations retain the existing path.

## Historical correctness

Environment: one host with four NVIDIA GB200 GPUs, PyTorch `2.10.0+cu130`, CUDA 13.0, NVSHMEM 3.4.5, and CUTLASS DSL 4.4.2.

The deterministic oracle compares the cuLA NVSHMEM result with FLA CP at the same output/backward boundary. It checks output and active Q/K/V/g/beta gradients.

| World size | Global sequence | Heads | Fresh launches | Maximum absolute difference |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 1,024 | 4 | 3/3 pass | 0.0 |
| 4 | 4,096 | 8 | pass | 0.0 |
| 4 | 8,192 | 16 | pass | 0.0 |

The opt-in integration suite, which also includes a CP=2 regression, reports `3 passed`.

## Historical full cuLA forward latency

The CUDA-event timer in `benchmarks/bench_cp_predecessor_nvshmem.py` wraps the complete `chunk_kda` forward call in inference mode, including CP preprocessing and the remaining local forward kernels. The `fla` and `nvshmem` backends both call cuLA; the selected CP preprocessing path differs.

Measurements use BF16, 20 warmups, 60 iterations, five in-process repeats, and the median of each repeat's rank-max iteration median. Backend order is rotated between shapes.

| Shape | Full cuLA forward with FLA CP preprocessing | Full cuLA forward with NVSHMEM | Improvement |
| :--- | ---: | ---: | ---: |
| `4096x8` | 0.6317 ms | 0.5680 ms | 10.08% |
| `8192x16` | 0.6112 ms | 0.5662 ms | 7.36% |

These historical runs showed lower full-forward latency after the optimization; the earlier implementation had been 12.5–13.7% slower at these cells. The historical improvement was below the 20% target.

## Synchronization repair requires fresh performance validation

Commit `f989099d182fd74f3cfd839dc0f9583a6954e7b9` added completion ordering for slot reuse and preserved publication visibility before peer reads. The historical correctness and latency tables above describe the earlier implementation. Their timing applicability ends at that implementation; the repaired path requires fresh matched measurements.

On the repaired tree, CP=2/4 complete forward/backward checks at sequence lengths 256/512 with one head had zero maximum output and Q/K/V/g/beta gradient differences. A small matched CP=4 probe (sequence length 1,024, four heads, 10 iterations × two repeats) measured full cuLA forward rank-max medians of 0.9850 ms with FLA CP preprocessing and 0.9710 ms with NVSHMEM. The repeat ranges overlapped. Larger-shape and graph performance, plus optional ready/wait-in-graph mode, remain unverified.

## Rejected experiments

- Chained predecessor publication serialized the CP ranks and regressed both cells.
- Per-peer ready signals were correct but slower than the collective barrier on this one-host topology.
- Connection counts three and four were slower than two.
- Eight-warp remote-merge candidates regressed the 8192x16 cell.
- A CUDA Graph comparison did not produce a valid FLA baseline and is not included.

## Reproduction

```bash
benchmarks/run_cp4_nvshmem_optimized.sh
```

The runner selects `fla` or `nvshmem` for each benchmark invocation and sets the corresponding overlap opt-in. It uses the repository-vendored FLA CP interfaces.

Set `PYTHON` if the repository virtual environment is not at `.venv/bin/python`. The machine must provide four visible GPUs and `nvshmem4py`.
