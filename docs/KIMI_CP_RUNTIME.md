# cuDNN KDA Kimi CP runtime

## Scope

cuLA owns the distributed execution layer around cuDNN Frontend KDA. cuDNN
owns local KDA forward/backward and, on Blackwell, span summaries and ordered
FP32 affine-summary composition inside the KDA apply operations. Hopper uses
the same public layer through the ordinary cuDNN state ports described below.
Frameworks own model-specific tensor layouts, gate parameterization, and
construction of the global packed sequence metadata.

The public surface intentionally has three KDA-specific layers:

- `KimiCPPlan`: immutable CPU metadata for one contiguous packed-THD shard.
- `KimiCPBoundaryTransport`: the narrow ordered-summary propagation contract,
  with `AllGatherKimiCPTransport` as the exact prepared implementation.
- `cudnn_kda_cp`: the differentiable distributed KDA call.

There is no generic backend hierarchy. The runtime has one narrow
architecture selector because cuDNN exposes different summary contracts on
Hopper and Blackwell, but both implementations remain KDA-specific and use
cuDNN state contracts directly. A future hierarchical or scan implementation
can replace only boundary-summary propagation without changing planning,
local KDA, autograd, or the framework adapter.

## Ownership boundary

```text
framework adapter
  layout/gate canonicalization, global cu_seqlens, process group
          |
          v
cuLA Kimi CP runtime
  shard plan, boundary-only summaries, boundary transport, distributed autograd
          |
          v
cuDNN Frontend
  Blackwell summaries/composition or Hopper state ports, local KDA fwd/bwd
```

Framework-specific compatibility does not belong in the runtime.  In
particular, flattened Megatron `dt_bias`, non-safe gate preprocessing, and
`[1,T,H,D]` wrappers must be canonicalized before calling cuLA.

## Packed shard plan

`KimiCPPlan.from_global_cu_seqlens` accepts CPU global boundaries and either a
balanced partition or explicit global shard offsets.  It derives:

- clipped local `cu_seqlens`;
- first and last local sequence IDs;
- the first and last boundary token spans;
- the number of preceding and following ranks in those sequence chains;
- whether any document crosses a shard boundary anywhere in the group.

Plan construction is CPU-only and must happen once per packed microbatch, not
once per layer.  The same plan is reusable by every KDA layer.

When every internal shard boundary is a document boundary,
`requires_boundary_exchange` is false on **every rank**. The runtime then uses
native local KDA/autograd without boundary summaries, state probes or transport.
The operands, dtypes and batch-invariance option are unchanged. A locally
isolated rank must still join the boundary exchanges if another document crosses
ranks elsewhere in the group. Manually constructed plans default to the
conservative exchanging path. The paired benchmark
`benchmarks/bench_kda_independent_shards.py` checks all outputs and five gradients,
including weak decay and an isolated-rank/crossing-peer control.

Only the first and last local spans can cross rank boundaries under the
contiguous-shard contract.  Forward therefore summarizes only the last local
span; backward summarizes only the first.  This is the boundary-only strategy
validated by the Ant Megatron 256K workload (20 short samples plus two long
samples), where it removed the full-local-summary overhead.

## Forward and backward

Forward:

1. Produce dense FP32 `(H, M)` for the last local span.
2. All-gather H and M into separate dense typed buffers.
3. Select only preceding ranks belonging to the first local sequence.
4. Pass them as `preceding_state_update` and `preceding_transition`.
5. Let cuDNN compose the rows and seed the first local sequence.

Backward performs the symmetric reverse chain:

1. Produce `(G, M^T)` for the first local span.
2. All-gather the transition in its stored-domain orientation.
3. Select following ranks belonging to the last local sequence.
4. Pass them as `following_state_grad` and `following_transition`.
5. Let cuDNN compose the reverse chain and compute local tensor and gate gradients.

Native backward context contains per-token intermediates. It is reused only
when the summary covers the complete local shard. A multi-document shard's
prefix-only summary cannot supply context for the full apply operation; apply
prepares its own intermediates in that case.

The state payload and transition remain FP32. cuLA exposes no merge-precision
switch; the cuDNN apply API owns the fixed high-precision state chain. The
public cuDNN Frontend 1.32.2 wheel does not contain this API. Until a compatible
release is published, use the tested source revision
`9e056425989e75f406a5ce3ad58cb563e4dff8b5` as shown in `USAGE.md`; the runtime
also checks the required call signatures and fails early on older builds.

### Hopper (SM90) native summary and state-probe backends

cuDNN Hopper exposes ordinary FP32 `initial_state`, `final_state`,
`d_final_state`, and `d_initial_state` ports, but not the FROST summary graph.
`cudnn_kda_cp(backend="auto")` therefore selects `hopper-native-summary` on
SM90 for standard canonical training shapes (`K = V = 128`, BF16 `q/k/v`, FP32
`g`) and `frost-summary` on SM100 and newer:

- **`hopper-native-summary` (SM90 default)**: Pure-Python CuTeDSL WGMMA
  (`BT=64`) kernels (`cula/ops/kda/sm90/cp/summary_fwd.py`, `summary_bwd.py`,
  and `compose.py`) compute FP32 `(H, M)` in one forward pass over the last
  local boundary span, FP32 `(G, M^T)` in one reverse pass over the first local
  boundary span, and fuse multi-rank causal IEEE-FP32 affine composition into a
  single persistent kernel launch (`compose_affine_summaries_sm90`). Both
  summary stages use 2-CTA/SM 8-warp K1 preprocessing (register-resident log2
  prefix sum, single-pass fast path with asynchronous TMA workspace stores
  overlapped with `L`/`M_qk^T` Tensor Core computation, and automatic
  overflow-free fallback for extreme decays such as `g = -8.0`), dedicated
  zero-spill Hopper WGMMA scans (`m64n128k16`/`m64n64k16`, dynamic `32/240`
  warpgroup registers, zero-transpose `K_SW128 <-> MN_SW128` SMEM duality,
  triple-buffered `STAGES=3` transition scans, and persistent FP32 register
  accumulators), exact algebraic boundary-endpoint & transition-reuse pruning
  (`compute_transition=False` with multi-strip `init_h`/`init_g` seeding),
  config-only `(device, H)` compile caching, and CUDA Graph capture safety.
- **`hopper-state-probe` (SM90 compatibility fallback)**: Evaluates zero and
  embedded-identity initial states through ordinary `kimi_delta_attention` and
  subtracts the two FP32 final states (`H + M - H`), plus a first-span
  `kimi_delta_attention_bwd` for `G`. Retained for explicit comparison, GVA
  (`H_v != H_k`), and non-128 head-dimension fallback.

Both SM90 backends compose the selected rank chain in strict IEEE FP32 and
reject an enabled PyTorch TF32 matmul policy; callers must retain
`torch.backends.cuda.matmul.allow_tf32 = False` so the advertised FP32 boundary
contract cannot silently change with a process-global setting.

The Hopper backward engine requires canonical inputs: normalized q/k,
post-sigmoid beta (`allow_neg_eigval=False`), and natural-log g
(`gate_domain="log"`). Framework adapters must apply q/k normalization, beta
sigmoid (and any `2 * sigmoid(beta)` scaling for negative eigenvalues), and
safe-gate / log-domain conversion before calling cuLA so PyTorch owns those
outer chain-rule gradients. The SM90 `cudnn_kda_cp` wrapper rejects unsupported
in-kernel flags, `gate_domain != "log"`, and `allow_neg_eigval=True` before
boundary communication rather than failing in the pinned cuDNN apply step or
silently producing incomplete gradients. The standalone SM90 summary operators
(`kda_summary_fwd_sm90` and `kda_summary_bwd_sm90`) additionally support
`gate_domain="log2"` and `allow_neg_eigval=True` for direct callers that supply
their own apply engine.

The ordinary cuDNN Hopper backward state contract requires one FP32 state row
per local sequence; its `state_indices` indirection is forward-only. The SM90
compatibility backend therefore materializes `initial_state`, `d_final_state`,
and the returned state gradient with shape `[N, H, V, K]` during backward. Each
live dense state tensor costs `4 * N * H * V * K` bytes (2 MiB per sequence for
`H=32`, `K=V=128`). Only the single-row incoming state is retained across the
forward/backward interval; the zero-padded initial state is rebuilt when
backward begins. Packed workloads with many local short samples must still
include the transient linear backward state storage in their memory plan. A
future compact backward state port in cuDNN could remove it without changing
cuLA's public distributed interface.

## Current transport and rejected chain experiment

The first implementation uses two typed `all_gather_into_tensor` calls per
direction. Keeping H and M separate preserves the dense layout required by
cuDNN without a CP-sized repack buffer; total communication bytes are unchanged.
It still materializes every rank's summary on every rank, so CP32/CP64 profiling
should decide whether a topology-aware exact-order transport is worth adding. A
tree or scan must not silently reassociate FP32 products and change the
numerical contract.

## 1M logical-CP64 KDA E2E emulation

The four-GPU environment cannot measure real 64-GPU scaling. The E2E
emulator therefore maps representative logical ranks `0/21/42/63` onto four
physical processes, uses 16,384 local tokens per logical rank, and executes 63
real NCCL ring hops with the 4 MiB FP32 `(H,M)` payload in each direction. The
local summaries, cuDNN concatenated-summary KDA apply, backward summaries, and
local backward are real cuDNN operations. No DSA stage is included.

The default shape is 1,048,576 global tokens, logical CP64, `H=32`, and
`K=V=128`. The harness reports total CUDA/wall time, transport and preparation
time, peak memory, proxy loss, output norm, gradient norms, and finiteness after
one warmup. These measurements model the serial CP64 dependency length on the
local four-GPU fabric; they do not model 64-GPU topology, cross-node contention,
or aggregate bisection bandwidth. The reproducible harness is
`benchmarks/large_cp_emulation/bench_kda.py`; its logical topology and
benchmark-only transport remain outside the production CP runtime.

Results from the retired stand-alone merge API are intentionally not presented
as current numbers. Re-run the harness with the cuDNN Frontend version under
evaluation before using it for a performance decision.

## Prepared large-CP transport

The convenience path allocates its gathered H and M tensors on each forward and
backward call. At large CP this creates avoidable allocator traffic: for
`H=32`, `K=V=128`, and CP64, the two gathered tensors total 256 MiB.

`AllGatherKimiCPTransport.prepare` allocates those FP32 buffers once. The same
transport can be reused by every KDA layer that executes sequentially on one
CUDA stream because the buffers are not retained by the local autograd graph.
Use one prepared transport per concurrently executing stream. Shape, device,
world-size, dtype, and contiguity are validated before every collective.
`required_workspace_bytes` reports the exact allocation before materializing
it; the standard CP64 shape above requires 256 MiB.

```python
from cula.distributed import (
    AllGatherKimiCPTransport,
    build_kimi_cp_plan,
    cudnn_kda_cp,
)

plan = build_kimi_cp_plan(global_cu_seqlens_cpu, group=cp_group)
transport = AllGatherKimiCPTransport.prepare(
    plan,
    heads=32,
    key_dim=128,
    value_dim=128,
    device=q.device,
)

# Reuse `plan` and `transport` across compatible KDA layers.
output = cudnn_kda_cp(
    q,
    k,
    v,
    g,
    beta,
    local_cu_seqlens,
    plan=plan,
    group=cp_group,
    boundary_transport=transport,
)
```

The transport contract returns only the ordered FP32 `(state_update,
transition)` rows belonging to the boundary sequence. It does not compose the
state or expose framework layouts and local KDA details. This is the intended
extension point for future topology-aware CP64 implementations.

CUDA Graph is an execution mode, not a CP algorithm. The prepared transport
provides stable collective addresses; full graph capture also depends on the
process group and cuDNN summary-apply implementation supporting capture.

## Validation ladder

1. CPU plan tests, including the 256K 20-short/2-long partition.
2. Helper tests for boundary selection and mandatory FP32 payloads.
3. Two-rank distributed comparison with monolithic cuDNN forward and gradients.
4. CP4/CP8 128K and 256K packed-THD accuracy/performance regression.
5. CP16/CP32/CP64 accuracy, peak memory, collective scaling, and loss checks.
6. Warm CUDA Graph capture/replay after reusable workspace is introduced.
