# NVSHMEM CP overlap

## Scope

This opt-in backend overlaps KDA CP preprocessing with an NVSHMEM symmetric-memory
state exchange. This guide describes the CP=2 predecessor-only topology; the
[CP=4 guide](nvshmem_cp4_optimized_2026-07-22.md) covers multi-predecessor assembly.
General FLA CP communication remains available through the existing backend.

## Historical locked CP=2 full-forward performance

The historical implementation was recorded at commit `6823a3a`. The locked CP=2 matrix used BF16, 20 warmup iterations, 60 measured
iterations, and five process repeats per cell. The score is the median of the
five per-run mean rank latencies. All six cells had five valid runs, the
fairness checks passed, and there were no timeouts.

| Cell | Full cuLA forward with NVSHMEM | Full cuLA forward with NCCL symmetric memory | Full FLA CP KDA forward | vs NCCL | vs FLA |
| --- | ---: | ---: | ---: | ---: | ---: |
| graph 4096x8 | 0.1517 ms | 0.1750 ms | 0.2400 ms | -13.3% | -36.8% |
| non-graph 4096x8 | 0.5700 ms | 0.6731 ms | 0.7571 ms | -15.3% | -24.7% |
| graph 8192x8 | 0.2531 ms | 0.2763 ms | 0.3663 ms | -8.4% | -30.9% |
| non-graph 8192x8 | 0.5857 ms | 0.6762 ms | 0.7670 ms | -13.4% | -23.6% |
| graph 8192x16 | 0.3154 ms | 0.3601 ms | 0.4643 ms | -12.4% | -32.1% |
| non-graph 8192x16 | 0.5767 ms | 0.6770 ms | 0.7910 ms | -14.8% | -27.1% |

Negative percentages denote lower latency. NVSHMEM overlap won all six cells.
The Megatron measurements collected by the original harness are omitted because
they measured full training iterations and are not comparable with this
operation-level benchmark.

## Historical GB200 validation

The upstream-ready branch was revalidated on two GB200 GPUs with NVSHMEM 3.4.5. Forward
output and active Q/K/V/g/beta gradients matched the FLA-preprocessing baseline
exactly (`max_abs_diff=0.0`). A five-repeat non-graph check at 8192x8 produced a
`0.5636 ms` median rank-max latency, versus `0.6076 ms` for cuLA with FLA CP
preprocessing on the same branch and run protocol.
See
[`nvshmem_predecessor_handoff_report.json`](nvshmem_predecessor_handoff_report.json)
for the repeat values and environment.

## Synchronization repair and current measurement scope

Commit `f989099d182fd74f3cfd839dc0f9583a6954e7b9` repaired slot-reuse completion ordering and publication visibility. The timing tables and GB200 measurements above describe the earlier implementation. Their timing applicability ends at that implementation; fresh matched measurements establish performance for the repaired path.

The repaired tree passed CP=2/4 complete forward/backward checks at sequence lengths 256/512 with one head and zero maximum output and Q/K/V/g/beta gradient differences. A small matched CP=4 probe (sequence length 1,024, four heads, 10 iterations × two repeats) measured full cuLA forward rank-max medians of 0.9850 ms with FLA CP preprocessing and 0.9710 ms with NVSHMEM. The repeat ranges overlapped. Larger-shape and graph performance remain unverified.

The CUDA-event timer in `benchmarks/bench_cp_predecessor_nvshmem.py` wraps the complete `chunk_kda` forward call in inference mode. Backend `fla` measures full cuLA forward with vendored FLA CP preprocessing; backend `nvshmem` measures full cuLA forward with NVSHMEM.

## Current stream and graph ordering

The supported NVSHMEM global team has one completion dependency shared across slots, shapes, and compatible process groups. Each submission waits for the preceding collective before starting publication; cold symmetric allocation drains that dependency before its host collectives. Host submissions must use the same operation order on all ranks.

Each symmetric slot carries a CUDA completion event recorded after the consumer-completion barrier. A caller on another stream waits for that event before overwriting the slot. Ordinary copy publication uses the same dependency. Cached receive tensors carry a separate consumption event recorded after the local copy or recurrence merge. The communication stream waits for that event before the next fetch or all-gather overwrites the tensor.

CUDA graph capture disables signal publication, including when `CULA_CP_NVSHMEM_READY_WAIT_IN_GRAPH=1` is requested. Publication before peer reads requires `CULA_CP_NVSHMEM_ENFORCE_VISIBILITY=1` (the default) or `CULA_CP_NVSHMEM_PRE_BARRIER=1`. With both settings disabled, capture skips the publication barrier. The completion barrier follows peer reads and orders later slot reuse. The captured Python signal epoch stays fixed across replay, so readiness signals are confined to eager execution. External CUDA event nodes preserve slot completion tracking across capture, replay, and later eager submissions.

The slot event orders reuse across submitting streams:

```mermaid
sequenceDiagram
    participant S as Caller stream S
    participant R as Remote consumer
    participant T as Caller stream T
    S->>R: Publish slot 0 state A
    R-->>S: Finish reads and completion barrier
    Note over S,T: Record slot 0 completion event
    T->>T: Wait for slot 0 completion
    T->>R: Publish slot 0 state C
```

## Reproduce

```bash
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NVSHMEM_DISABLE_CUDA_VMM=1
export NVSHMEM_SYMMETRIC_SIZE=256M
export NVSHMEM_IB_ENABLE=0
export CULA_CP_OVERLAP=1
export CULA_CP_COMM_BACKEND=nvshmem
export CULA_CP_ALLOW_FALLBACK=0
export CULA_CP_NVSHMEM_READY_WAIT=1

torchrun --standalone --nproc-per-node=2 \
  benchmarks/check_cp_predecessor_nvshmem.py

for backend in fla nvshmem; do
  torchrun --standalone --nproc-per-node=2 \
    benchmarks/bench_cp_predecessor_nvshmem.py \
    --backend="$backend" --sequence-length=8192 --heads=8 \
    --warmup=20 --iterations=60 --repeats=5
done
```

The main loop uses the repository-vendored FLA CP interfaces and runs with the standard training installation plus the NVSHMEM dependencies. Each benchmark invocation sets its backend and overlap opt-in from `--backend`.

The optional `fla_full` comparison requires a separate external FLA installation exposing `fla.ops.kda.chunk_kda`; that module is absent from the standard training installation. Install a compatible external FLA package before running this optional full FLA forward comparison:

```bash
torchrun --standalone --nproc-per-node=2 \
  benchmarks/bench_cp_predecessor_nvshmem.py \
  --backend=fla_full --sequence-length=8192 --heads=8 \
  --warmup=20 --iterations=60 --repeats=5
```

`NVSHMEM_DISABLE_CUDA_VMM=0` failed during NVSHMEM initialization with
`cuMemCreate` status 800 on this GB200/NVSHMEM 3.4.5 environment. cuLA does not
override the setting because other NVSHMEM installations may require a
different policy.
