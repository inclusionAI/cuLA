# Hopper SM90a Gated DeltaNet (GDN v1) Prefill

## Public API and Contract

Entry point: `cula.gdn.chunk_gated_delta_rule` (along with `warmup_sm90_gdn`,
`is_sm90_gdn_prefill_available`, `get_sm90_gdn_prefill_backend`,
`get_sm90_gdn_prefill_backend_identity`, `CPMode`, and `NotSplittableError`).

| Dimension | Supported values |
| --- | --- |
| Architecture | NVIDIA Hopper SM90a |
| Query/key heads (`Hq = Hk`) | `Hq >= 1` |
| Value heads (`Hv`) | `Hv // Hq in {1, 2, 3, 4}` (MHA, GVA 2:1, Qwen3.5/3.8/4 3:1, GVA 4:1) |
| Packed sequences (`N`) | `N >= 1`, each sequence non-empty (`int32` or `int64` `cu_seqlens`) |
| Total tokens (`T`) | Dynamic within `int32` indexing |
| Head dimensions | `K = V = 128` |
| Data types | BF16 (`q`, `k`, `v`, `output`); FP32 (`g`, `beta`, recurrent state) |
| Scalar log decay (`g`) | Optional `[T, Hv]` FP32, finite and non-positive (`g <= 0`); `None` means `0.0` (no decay) |
| Update gate (`beta`) | Optional `[T, Hv]` FP32, finite; `None` means `1.0` |
| State layout | Dense `[N, Hv, V, K]` or paged `[num_slots, Hv, V, K]` with `initial_state_indices` / `final_state_indices` (`-1` sentinel) |
| Input layout | Contiguous or non-contiguous 3D token-major views for `q`/`k`/`v` (16-byte inner alignment) |
| CuTe DSL | `nvidia-cutlass-dsl>=4.6.2,<4.9` |
| Backend identity | `sm90a_cutedsl_gdn_prefill_v1` |

Unsupported devices, CuTe DSL versions, or shapes fail before compilation or
launch without falling back to external libraries. Setting
`validate_inputs=True` enforces sequence bounds, `g <= 0`, finiteness, and
paged state slot uniqueness on device (synchronizing); the default path checks
only tensor metadata and storage overlap without device-to-host synchronization.

## Numerical Stability

Standard GDN v1 uses scalar per-head log-decay `g[t, hv] <= 0` with chunk-local
inclusive prefix sum `G[t] = sum_{u<=t} g[u] <= 0`. Because scalar decay factors
outside the `K = 128` dot product:

- All causal intra-chunk exponents `G[i] - G[j]` (`i >= j`) are non-positive.
- All prior-state decay exponents `G[t]` and chunk-tail exponents
  `G[L - 1] - G[t]` (`t < L`) are non-positive.
- Every exponential lies in `[0, 1]`, eliminating FP32/BF16 overflow and
  `0 * inf = NaN` hazards even under extreme reset decays (`g = -50.0`).
- Diagonal `8x8` blocks of `I + L` are saved in FP32 before BF16 conversion and
  inverted in FP32 via `CollectiveInverse` before HMMA block merges.

## Paged State Pools, Workspace Lifecycle, and CUDA Graphs

- Slot `-1` denotes zero initial state or a skipped final store. Non-negative
  final slots must be unique; in-place pool updates are supported when both
  index vectors are provided and no sequence writes a slot read by a different
  sequence.
- `warmup_sm90_gdn(..., max_tokens=...)` compiles standard routes and sizes the
  current stream's eager workspace slab.
- During CUDA Graph capture, workspace slabs, dummy tensors, and CP scratch are
  allocated from PyTorch's graph memory pool so eager slab growth or
  `cula.ops.gdn.sm90.prefill.clear_workspace()` never invalidates captured
  addresses.
- Eager host submission is serialized per `(device, stream)`, making concurrent
  multi-stream and multi-thread execution race-free without global TensorMap
  buffers.

## Two-Stage WY Kernel Architecture

Stage 1 prepares the WY factors once per 64-token chunk. Stage 2 consumes
them in sequence order. [Dispatch](../cula/ops/gdn/sm90/prefill.py) selects
a schedule using host-visible shapes and the device SM count. V64 and V128
denote the number of value rows owned by a CTA. The public state always
has shape `[V, K] = [128, 128]` per sequence and value head. Each such pair
creates two V64 jobs or one V128 job.

### Stage 1 — Packed metadata and WY factors

For packed batches with `2 <= N <= 32` on fused Stage 2 routes (`need_h=False`),
`GDNK1Kernel` computes all sequence metadata inline (`inline_meta=True`, 74 KiB
SMEM, still three CTAs per H20 SM): warp 0 runs a 5-step Hillis-Steele inclusive
prefix scan over `cu_seqlens` into shared memory, CTA 0 publishes
`seq_chunk_offsets`, exact equal-chunk `common`, stable descending LPT32 ranks,
and zeroes the Stage 2 control tail in parallel, and every CTA resolves
`(chunk_start, valid_tokens)` via a 5-step branchless shared-memory binary
search—eliminating a separate metadata launch. Larger batches (`N > 32`) or
split `ws_h` routes use a single 128-thread `GDNChunkMetaKernel` CTA with the
same layout. The capacity bound `max_chunks = (T - N) // 64 + N` avoids a
device-to-host read on every launch and graph replay. Single sequences bypass
metadata construction, and `GDNK1Kernel` clears Stage 2 control words in CTA 0
while using a dedicated self-resetting per-stream work counter
(`k1_dedicated_counter`) so eager execution issues zero `cuMemsetD32Async` calls
across all routes (CUDA Graph capture allocates a graph-local counter reset).

[`GDNK1Kernel`](../cula/ops/gdn/sm90/gdn_k1_kernel.py) uses 128 threads and
73–74 KiB of aligned shared memory per CTA (`REG:162–168`, three CTAs per H20
SM). It computes `Q @ Kᵀ` and `K @ Kᵀ` once per query head and chunk,
overlapping WGMMA with the gate scan.

- **MHA** (`Hv == Hq`). For single and packed inputs, K1 launches one CTA
  per tile below 512 tiles and 234 persistent CTAs at or above that threshold
  (`total_tiles = Hq * max_chunks`). CTAs traverse chunks in reverse order,
  skip packed padding, overlap the `W` TMA store with `U0` epilogue packing,
  and prefetch the next tile's Q, K, and `g`/`beta` gates via TMA/`cp.async`.
- **GVA** (`Hv > Hq`). One CTA handles each query tile and reuses the raw
  products across its value heads, switching to 234 persistent CTAs with
  dynamic work stealing at `>= 512` tiles. With 3:1 grouping and both gates
  present, warp 2 stages the next head's `g` and `beta` via `cp.async`, and
  `s_g_exp` pre-multiplies `beta * exp2(G)` inside `_scan_gates`.

For gated inputs (`g is not None`), warp 2 computes each chunk's midpoint
`g_mid = (g_min + g_max) / 2` directly from monotonic prefix endpoints
(`p[0]` and `p[valid - 1]`) and stages split exponential factors
`exp2(G[r] - g_mid)` and `exp2(g_mid - G[c])` inside temporarily inactive
shared memory (`akk_buf`, zero extra SMEM) whenever `g_max - g_min <= 120`,
eliminating per-element `MUFU.EX2` calls in the causal triangular epilogue
while falling back to direct `exp2(G[r] - G[c])` for extreme reset decays.
When `1e-4 <= |scale| <= 1e4`, K1 folds `scale` into `ws_g_factors[0]` so
Stage 2 skips per-token scale multiplies (passing `1 / scale` only for the
scalar `chunk_decay` step). The triangular and WY epilogues use vectorized
64-bit shared-memory loads (`LDS.64`) and packed BF16 conversion
(`F2FP.BF16X2`), skip strictly upper-triangular `s_inverse` matrix transfers,
and specialize full 64-token tiles (`full_tile=True`) separately from masked
tails. K1 fully initializes the FP32 8×8 diagonal blocks, including the unit
diagonal, before BF16 rounding.
[`CollectiveInverse`](../cula/ops/gdn/sm90/collective_inverse_hmma.py)
runs Levels 1–2 within each warp (`garbage_filled_diagonal=False`), hoists
`A_inv` `LdMatrix` loads across Levels 2–4, uses 128-bit bank-conflict-free
`partial` transfers (`STS.128`/`LDS.128`), and interleaves Level 4 `left`/`right`
accumulators to reduce peak register pressure by 8 registers. Warp 3 issues
the `A_qk` TMA store while warps 2–3 begin Level 3. For packed varlen batches,
`run_cross_warp` short-circuits Level 3/4 when `valid_tokens <= 16` and Level 4
when `valid_tokens <= 32`. The final merge produces the 64×64 inverse. K1
publishes BF16 `ws_aqk`, `ws_w` and `ws_u0` plus FP32 prefix and tail decay
factors in `ws_g_factors`.

### Stage 2 — Fused recurrence

[`GDNK2Kernel`](../cula/ops/gdn/sm90/gdn_k2_kernel.py) keeps the recurrent
state `S` in FP32 registers and loads/stores `initial_state`/`final_state` via
64-bit streaming global instructions (`ld/st.global.cs.v2.f32`). The state
update uses two serial WGMMA stages (`SW`/`O1`, then `O2`/`S_update`). On V64
(`single_state_owner=True`), `O2` accumulates into a separate `o2_acc`
fragment right inside `O1`'s shadow after `val_dec_a` kills `sw_acc` (192 peak
fragment registers, `REG:224–236`, zero spills), allowing `SW → O1 → O2 → S_update`
to issue with zero inter-stage Tensor Core bubbles, combining `out_acc * gs + o2_acc`
with fused FFMA, and hiding next-chunk `in_pipe` wait inside `S_update`'s shadow
with deferred `in_pipe` release during `SW+O1`. In token-major notation, with
`S` denoting the incoming state, the chunk computes

```text
O      = (scale * exp(G))[:, None] * (Q @ Sᵀ) + A_qk @ U
U_dec  = exp(G[last] - G)[:, None] * U
S_next = exp(G[last]) * S + U_decᵀ @ K
```

`A_qk` already includes the output scale.

- **Staggered & tail-wave continuation.** With `jobs > sm_count` and a
  partial final wave (`sm_count < tail_jobs < 2 * sm_count`), the planner
  leaves full prefix waves unsplit and splits only the trailing wave into `D`
  segments across `R` rounds (`tail-wave staggering`), bounding private
  checkpoint storage (`_checkpoint4`, 128-bit L2-streaming `.cg.v4.f32`) to
  `< 10 MiB`. V64 (`single_state_owner=True`, 256 threads) covers H20
  single-sequence Qwen (`Hv=48`, 1K–16K: `D=4, R=5`) and MHA (`Hv=64`,
  4K–16K: `D=3, R=5`). V128 (`384` threads, `REG:168` avg) peels first/last
  segment boundaries outside the middle loop so steady-state iterations stay
  branchless. If packed chunk counts differ on replay, the kernel dynamically
  falls back to unsplit chains without recompilation.
- **Persistent packed V128.** For `1 < N <= 32` and
  `jobs = N * Hv > sm_count`, a non-cooperative grid launches `sm_count`
  CTAs (384 threads, `REG:168`). Unused I/O warps 2–3 exit immediately;
  warp 0 claims LPT-ordered jobs via atomic increment, decodes sequence
  metadata once into a 4-stage shared-memory job FIFO (`job_pipe`, 192 B
  SMEM), and prefetches chunk 0 of the next sequence into `in_pipe` while
  warp 1 and the two compute warp groups retire the current sequence.
  Compute warp groups peel chunk 0 (`zero_first=True`, skipping `SW`/`O1`)
  and the final chunk (`need_update=False` when final state is discarded),
  keeping the steady-state loop branchless.

### Split state and output

When `N * Hv < sm_count`, dispatch can split state production from output
if CP and staggered continuation do not take precedence. The threshold
is `T >= 1024` for `2 * Hv <= sm_count`. Otherwise it is `T >= 2048` with
`ws_h <= 384 MiB`.

- **Separate launches.** `GDNStateKernel` publishes the pre-decay state
  `H` in `ws_h` and the unscaled corrected values `U` in `ws_u0`, using
  3-stage input / 1-stage output TMA buffering (`193.5 KiB` SMEM) and
  preloading all 16 FP32 tail-decay factors on both V64 and V128.
  Persistent `GDNOutputKernel` (P2) uses 256 threads and 226 KiB of shared
  memory (`REG:121`). It traverses chunks in reverse order to hit hot L2
  `ws_h`/`ws_u` slices written at the tail of `GDNStateKernel`, releases
  `q_pipe` immediately after `Q @ Hᵀ` to unlock all three HUG input stages,
  and overlaps the previous tile's `StMatrix` and store commit with the
  next `Q @ Hᵀ`.
- **Co-scheduled launch.** For `state_ctas <= min(56, sm_count)`,
  `GDNStateOutputKernel` combines both roles in one grid. State owners
  publish a ready prefix every eight chunks and at the end of the chain,
  after the H/U stores complete. Output workers claim a tile only when all
  its value slabs are ready. The launch stream clears the counters via
  asynchronous `cuMemsetD32Async` on every invocation, including graph replay.

All three output writers use TMA for complete chunks. For a ragged tail,
`_store_output_tail` applies the `K_SW128` XOR (`vector_col ^ (row & 7)`)
before loading each aligned eight-BF16 vector. The 128-bit
`LDS.128` / `STG.E.128` copies touch only valid rows.

## Intracard Split-T Context Parallelism

[`cp_driver.py`](../cula/ops/gdn/sm90/cp_driver.py) partitions one sequence
into `P` chunk-aligned segments after Stage 1. `use_intracard_cp` accepts
`CPMode.OFF`, `AUTO` and `FORCE`. The eager AUTO plans below apply to the
78-SM H20.

| Shape (`Hq/Hv`) | Tokens | P | Mode & value tiles (Pass 1 / Pass 2) |
| --- | --- | ---: | --- |
| TP4 (4/12) | `T >= 8192` | 3 | Single-launch fused `GDNCPPass1Kernel` (`P1A/P1B V64`) + `P2 V64` with inline TF32 scan (`0` standalone Scan launch) |
| TP8 (2/6) | `T == 4096` | 4 | Single-launch fused `GDNCPPass1Kernel` (`P1A/P1B V64`) + TF32 MMA Scan + `P2 V64` |
| TP8 (2/6) | `T >= 8192` | 7 | Single-launch fused `GDNCPPass1Kernel` (`S0 V64 + P1A/P1B V128`) + 3-stage TF32 MMA Scan + `P2 V64` on splits `1..6` |

1. **Single-launch fused Pass 1 (`GDNCPPass1Kernel`).** All Pass 1 roles
   (`P1A` local state, `P1B` transition matrix from register-initialized `I_K`,
   and `S0` direct split-0 output/state in Split-0-Direct mode) execute in a
   single CTA-partitioned kernel on the caller's stream (`use_env_stream=True`),
   eliminating multi-stream event/join bubbles. `P1A` and `P1B` pipeline
   per-`k_block` `S_update` WGMMAs with Window A `in_next` pre-wait and peel
   `lc == 0` to skip zero-state multiplies.
2. **TF32 MMA prefix scan (or inline `P=3` scan).** For `P = 3` (`n_mid = 1`,
   such as H20 TP4 at 8K–16K), Pass 2 (`GDNK2Kernel(inline_cp_scan=True)`)
   computes `states_p1[0] @ M_mid[0] + states_p1[1]` inline using 4-warp
   `SM80 MmaTF32Op((16, 8, 8))` over bank-conflict-free `48+48+32` strips
   (`stride = 136`, zero extra SMEM) while IO warp 0 overlaps chunk 0 TMA—
   eliminating the standalone prefix scan kernel and its full-chip drain.
   For `P >= 4`, `GDNCPPrefixScanKernel` uses 256/512 threads, `MmaTF32Op((16, 8, 8))`,
   bank-conflict-free strides (`132` for `C`, `136` for `M`), `kb` software
   pipelining, and a 3-stage `cp.async.128` `s_m` ring to propagate FP32 carries.
3. **Fused Pass 2.** `GDNK2Kernel` V64 processes all remaining segments
   (`0..P-1` in standard mode, `1..P-1` in Split-0-Direct mode) in parallel
   from their carries, writing output and the requested final state. CP needs
   no standalone K3 launch and allocates no per-chunk `ws_h`. This saves
   `ceil(T / 64) * Hv * 128 * 128 * 2` bytes of BF16 storage. At 8K–16K
   tokens that is 24–48 MiB for TP8, 48–96 MiB for TP4 and 128–256 MiB
   for forced CP with `Hv=32`.

Eager execution caches partition plans, compiled kernels, metadata, events
and scratch. During CUDA Graph capture, AUTO uses the non-CP path. FORCE
runs Pass 1, Scan (when `P != 3`), and Pass 2 sequentially on the capture
stream with graph-owned scratch.

## H20 Benchmark and Verification Summary

Measured on NVIDIA H20 (78 SMs, CUDA 13.1, PyTorch 2.11, CuTe DSL 4.8.1)
against FLA 0.5.2. The [benchmark](../benchmarks/bench_gdn_prefill.py)
computes each speedup as mean FLA latency divided by mean cuLA latency,
then takes the geometric mean across rows.

| Measurement | Result |
| --- | ---: |
| Production geometric mean (12 rows) | 2.39× (range 2.04×–4.22×) |
| Issue #76 matrix geometric mean (28 rows) | 2.29× (range 2.01×–6.29×) |
| Combined geometric mean (40 rows) | 2.32× (range 2.01×–6.29×, 40/40 >= 2.01×) |
| [SM90 prefill tests](../tests/test_gdn_prefill_sm90.py) | 73/73 passed (0 `DSLOptimizationWarning`) |
| NaN-poison workspace/output stress across all routes | 100/100 passed (`nan_out=0`) |
| Register spills across compiled specializations | 20/20 cubins spill-free (`STACK:0 LOCAL:0`) |
| Compute Sanitizer (memcheck, initcheck, synccheck, racecheck) | 0 errors or hazards |
