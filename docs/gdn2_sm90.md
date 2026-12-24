# Hopper SM90a Gated DeltaNet-2 (GDN2) Prefill

## Public API and Contract

Entry point: `cula.gdn2.chunk_gdn2` (along with `warmup_sm90_gdn2`,
`is_sm90_gdn2_available`, `get_sm90_gdn2_backend`,
`get_sm90_gdn2_backend_identity`, `CPMode`, and `NotSplittableError`).

| Dimension | Supported values |
| --- | --- |
| Architecture | NVIDIA Hopper SM90a |
| Query heads (`Hq`) | `Hq >= 1` |
| Value heads (`Hv`) | `Hv // Hq in {1, 2, 3, 4}` (MHA, GVA 2:1, 3:1, 4:1) |
| Packed sequences (`N`) | `N >= 1`, each sequence non-empty (`int32` or `int64` `cu_seqlens`) |
| Total tokens (`T`) | Dynamic within `int32` indexing |
| Head dimensions | `K = V = 128` |
| Data types | BF16 (`q`, `k`, `v`, `b`, `w`, `output`); FP32 (`g`, recurrent state) |
| Log decay (`g`) | Finite, elementwise in `[-5, 0]` (accuracy contract; finite/NaN-free tested down to `-50.0`) |
| State layout | Dense `[N, Hv, V, K]` or paged `[num_slots, Hv, V, K]` with `initial_state_indices` / `final_state_indices` (`-1` sentinel) |
| Input layout | Contiguous or non-contiguous 3D token-major views (16-byte inner alignment) |
| CuTe DSL | `nvidia-cutlass-dsl>=4.5.1,<4.9` |
| Backend identity | `sm90a_cutedsl_gdn2_prefill_v1` |

Unsupported devices, CuTe DSL versions, or shapes fail before compilation or
launch without falling back to external libraries. Setting
`validate_inputs=True` enforces `g in [-5, 0]` and finiteness on device
(synchronizing); the default path treats them as caller preconditions.

### Workspace Lifecycle and CUDA Graphs

- Call `warmup_sm90_gdn2(..., max_tokens=...)` before CUDA Graph capture so
  compilation and per-stream workspace slab allocation occur outside capture.
- Call `cula.ops.gdn2.sm90.prefill.clear_workspace()` to release cached
  workspace slabs and view entries (`_WS_VIEWS` is bounded to `<= 4096` entries).

## Two-Stage Kernel Architecture

1. **Stage 0 (`GDN2ChunkMetaKernel`, `cula/ops/gdn2/sm90/gdn2_k1_kernel.py`)**:
   Single-CTA kernel launched only when `N > 1` (bypassed for `N == 1`).
   Populates `chunk_starts`, `chunk_valid_lens`, and `seq_chunk_starts` on GPU
   with static upper bound `max_chunks = (total_tokens - N) // 64 + N`, avoiding
   host-device synchronization during CUDA Graph capture.
2. **Stage 1 (`GDN2K1Kernel`, `cula/ops/gdn2/sm90/gdn2_k1_kernel.py`)**:
   Chunk-parallel `(num_chunks, Hq)` kernel (`chunk_size = 64`) that loads
   `q`, `k`, `b`, and `g` via 2-stage TMA, computes warp-level butterfly prefix
   scans for full 64-token chunks, builds blockwise-rebased intra-chunk factors
   (`A_qk`, `A_kk`) and their `CollectiveInverse` in aliased padded shared memory,
   and writes L2-resident Stage 1 workspaces (`q_bar`, `erase_bar`, `key_tail`,
   `A_qk`, `A_kk`, coalesced `(chunks, Hq, 4, 128)` `ws_gs_delta`, and `ws_gamma_end`).
3. **Stage 2 (`GDN2K2Kernel`, `cula/ops/gdn2/sm90/gdn2_k2_kernel.py`)**:
   Warp-specialized WGMMA recurrence consuming Stage 1 workspaces via 2-stage
   TMA loads. Overlaps output and state WGMMA chains, uses 2-stage output
   pipelining on `V = 64` sub-tiles, schedules sequences via longest-processing-time
   (LPT) ordering for `N <= 32` and linear assignment for `N > 32`, and supports
   indexed paged state pools (`-1` sentinel) and strided value/erase views.
4. **Intracard Context Parallelism (`cula/ops/gdn2/sm90/cp_driver.py`)**:
   Controlled by `use_intracard_cp` (`CPMode.OFF` / `AUTO` / `FORCE`). Executes
   Stage 1 once, overlaps segment-local `GDN2K2Kernel` recurrence (`S_loc`) with
   query-head transition-matrix computation (`M_seg` with `initial_state = I`,
   `v = w = 0`) on an auxiliary CUDA stream (falling back to single-stream
   execution during CUDA Graph capture), combines states via
   `S_end = S_0 @ M_seg + S_loc`, and runs the Stage 2 correction pass reusing
   the same Stage 1 workspaces.

## Blockwise-Rebased Stable Factorization

A naive chunk-start split `q_i * exp(G_i)` against `k_j * exp(-G_j)` overflows
FP32 whenever a 64-token chunk accumulates more than `ln(FP32_MAX) ~ 88.72` nats
of decay (`|g| > 1.386`), producing `0 * inf = NaN` in masked entries.

GDN2 instead splits each 64-token chunk into four 16-token sub-blocks with
sub-block start prefix `Gs(I)`, midpoint prefix `G_mid(I)`, and next-block
reference `REF(J)` (clamped to the last valid token for partial tails). Every
operand stored in shared memory carries only non-positive exponents:

```text
q~[i] = q_i * exp(G_i - Gs(B(i)))          # <= |q|
e~[i] = b_i * k_i * exp(G_i - Gs(B(i)))    # <= |b * k|
k^[j] = k_j * exp(REF(B(j)) - G_j)         # <= |k|
```

Per-pair corrections are folded in FP32 registers during fragment load:

- **Off-diagonal pairs `(I, J), J < I`**: scale the key fragment by
  `exp(Gs(I) - REF(J)) <= 1` in FP32 registers (avoiding FP16 underflow for
  distance-2 decay products such as `exp(-32)`). Adjacent pairs need no scaling.
- **Diagonal pairs `(I, I)`**: rebase both sides to the sub-block midpoint using
  `h[I] = exp(G_mid(I) - Gs(I))` (stored in BF16 with upper clamp `half_exp <= 126.0`
  to prevent `+inf * 0 = NaN` under extreme reset gates such as `g = -50.0`) and
  `ref_decay(I) = exp(REF(I) - Gs(I))` in FP32. Because `h[I]` enters every
  accumulated term as `(1 / h[I]) * (h[I] / ref_decay(I))`, its BF16 rounding
  cancels in the product while keeping folded midpoint exponents within
  `exp(+-37.5)` at the `g = -5` contract boundary.
