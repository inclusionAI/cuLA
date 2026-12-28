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
| Log decay (`g`) | Finite, elementwise in `[-5, 0]`. The `-50` reset regression checks finiteness only. |
| State layout | Dense `[N, Hv, V, K]` or paged `[num_slots, Hv, V, K]` with `initial_state_indices` / `final_state_indices` (`-1` sentinel) |
| Input layout | Contiguous or non-contiguous 3D token-major views (16-byte inner alignment) |
| CuTe DSL | `nvidia-cutlass-dsl>=4.6.2,<4.9` |
| Backend identity | `sm90a_cutedsl_gdn2_prefill_v1` |

Unsupported devices, CuTe DSL versions, or shapes fail before compilation or
launch without falling back to external libraries. Setting
`validate_inputs=True` enforces `g in [-5, 0]` and finiteness on device
(synchronizing); the default path treats them as caller preconditions.

### Numerical limits

Inputs, gates, initial state and scale must be finite, with `b,w` in
`[0,1]`. The caller must also keep the folded operands, products, inverse
entries and intermediate results representable in the precisions below.
The triangular systems must be sufficiently well conditioned for the
requested accuracy. Input validation does not estimate condition numbers
or check intermediate magnitudes.

For example, at `g = -5` the last block of a full chunk spans 75 nats.
Its last key can be amplified by about `2^54.2` during the diagonal fold.
An input key above `2^74` can overflow even when the corresponding query is
zero. Separately, all-one keys and erase gates with zero decay give
strict-lower entries of 128. At 20 tokens the magnitude of inverse entry
`[19,0]` is `128 * 127^18`, beyond FP32 range even for a zero right-hand
side. Such inputs lie outside the numerical contract.

### Paged state pools

Slot `-1` means zero initial state or a skipped final store. All other slots
must be in range, and non-negative final slots must be unique. To update a
pool in place, supply both index vectors and the same pool (same start
address and shape). Partial overlap is unsupported.

Within a shared pool, sequence `j` must never write a slot read by another
sequence `i != j`. K2 schedules these sequences independently. Same-sequence
in-place updates (`[0,1] -> [0,1]`) and shared read-only slots
(`[0,0] -> [2,3]`) are valid. Swaps (`[0,1] -> [1,0]`) require separate
input and output pools. The caller must uphold these conditions on every
launch and replay. Use `validate_inputs=True` outside capture for synchronous
diagnostics. The default path checks metadata without reading device values.

### Workspace Lifecycle and CUDA Graphs

- `warmup_sm90_gdn2(..., max_tokens=...)` compiles standard routes and sizes
  the current stream's eager workspace. For paged state, set
  `initial_state_indices_dtype` and `final_state_indices_dtype` to match the
  serving call. Each defaults to `cu_seqlens_dtype`.
- AUTO uses the standard route during capture. For FORCE CP, warm up
  `chunk_gdn2` with the target shape and options before capture. The captured
  CP passes run on the capture stream.
- During capture, workspace slabs, dummy indices and CP scratch are allocated
  from the CUDA Graph private memory pool managed by PyTorch. Keep external
  input and output buffers alive at their captured addresses across replays.
- `cula.ops.gdn2.sm90.prefill.clear_workspace()` drops eager slabs, cached
  views and CP caches. Replacing an eager slab on shape growth evicts stale
  views for that stream immediately. Eager cache growth and clearing leave
  captured scratch valid for the graph lifetime.
- Eager host submission from workspace selection through final K2/CP enqueue
  is serialized per `(device, stream)`, so concurrent host threads sharing one
  explicit CUDA stream cannot overwrite each other's Stage 1 factors.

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

GDN2 splits each 64-token chunk into four 16-token sub-blocks. `Gs(I)` is
the inclusive prefix at the first token of block I. `REF(J)` is the prefix
at the next block start, clamped to the last valid token. The three stored
BF16 operands use non-positive decay exponents:

```text
q~[i] = q_i * exp(G_i - Gs(B(i)))          # <= |q|
e~[i] = b_i * k_i * exp(G_i - Gs(B(i)))    # <= |b * k|
k^[j] = k_j * exp(REF(B(j)) - G_j)         # <= |k|
```

Per-pair corrections are folded in FP32 registers during fragment load:

- **Off-diagonal pairs `(I, J), J < I`**: scale the key fragment by
  `exp(Gs(I) - REF(J)) <= 1` in FP32 registers (avoiding FP16 underflow for
  distance-2 decay products such as `exp(-32)`). Adjacent pairs need no scaling.
- **Diagonal pairs** use an asymmetric split. For each channel let
  `u = (Gs(I) - REF(I)) / ln(2)` and `n = floor(u / 2)`. Multiply the query
  and erase operands by `h_left = 2^n` and the key by
  `h_right = 2^(u-n)`. In exact arithmetic their product restores the
  missing `2^u` factor. Scaling by `2^n` preserves the significand within
  the normal range. The right factor and folded operands still incur BF16
  rounding. Both exponents are capped at 126 to keep the scales finite for
  extreme resets outside the accuracy range.

K1 stores both scales in one 16-bit word. Seven bits hold `n`. The other
nine hold the BF16 bit-pattern difference between the rounded right scale
and `2^n`. Their ratio lies in `[1,4]`, including rounding up to 4, so the
difference is at most 256. This encoding preserves the rounded right scale.

### Triangular inverse

K1 forms the strict-lower erase matrix `L` with BF16 operands and FP32
accumulation. For each of the eight diagonal 8×8 blocks, it saves the
masked FP32 accumulator before BF16 conversion. `CollectiveInverse` forms
the unit diagonal, performs FP32 forward elimination and writes the block
inverse in BF16. The 8→16, 16→32 and 32→64 merges compute
`(-inv(D) @ C) @ inv(A)` using BF16 HMMA operands and FP32 accumulation.
The first product is rounded to BF16 for the second HMMA. At 32→64, paired
warps add the two FP32 partial products before the final BF16 store.

After the raw input pipeline drains, the padded BF16 inverse occupies bytes
`[0,9200)` and the FP32 diagonal seeds occupy `[10240,12288)` relative to
`raw_b`. The last merge borrows 4096 bytes of `k_prime` after all factor
reads finish. A warp-group barrier retires those partial reads before K1
reuses the buffer for the swizzled BF16 `A_kk` store.
