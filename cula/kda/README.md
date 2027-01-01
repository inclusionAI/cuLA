# `cula.kda` — KDA (Kimi Delta Attention) operators

Public entry points for KDA. For full examples (varlen, intracard CP, per-backend notes), see [`USAGE.md`](../../USAGE.md).

## API

| Symbol | Description | Arch | Direction |
|--------|-------------|------|-----------|
| `chunk_kda` | Chunked KDA with autograd and optional context parallelism (SM80: training orchestration, no CP) | SM80/SM90/SM100/SM103 | Forward + backward |
| `chunk_kda_fwd_intra` | Atomic intra + W/U composition from cumulative gates | SM100 (Blackwell) | Forward primitives |
| `flashkda_prefill` | KDA prefill (CuTeDSL K1+K2, intracard-CP capable) | SM90 (Hopper) | Forward only |
| `kda_prefill` | Public FlashKDA prefill entry point (GVA on SM80/SM90/SM100) | SM80/SM90/SM100 | Forward only |
| `kda_decode` | Single-token decode | SM100 | Forward |
| `fused_sigmoid_gating_delta_rule_update` | Decode state update | SM100 | Forward |

`chunk_kda_fwd_intra` and `flashkda_prefill` each call owned CuTeDSL implementations.
`kda_prefill` calls FlashKDA directly; there is no C++/CUDA extension fallback.
Grouped-value attention (GVA: `HV >= H`, `HV % H == 0`) is supported on SM80,
SM90 and SM100; GVA uses the serial prefill path and forced intracard CP raises.

## Prefill example

```python
import torch
from cula.kda import kda_prefill

B, T, H, D = 1, 1024, 4, 128
q = torch.randn(B, T, H, D, dtype=torch.bfloat16, device="cuda")
k, v, g = torch.randn_like(q), torch.randn_like(q), torch.randn_like(q)
beta = torch.randn(B, T, H, dtype=torch.bfloat16, device="cuda").sigmoid()
A_log = torch.randn(H, dtype=torch.float32, device="cuda")
dt_bias = torch.randn(H * D, dtype=torch.float32, device="cuda")

with torch.inference_mode():
    o, ht = kda_prefill(q, k, v, g, beta, A_log=A_log, dt_bias=dt_bias)
```

## Training

Install with `python -m pip install '.[training]'` from the repository root.
Use `'.[training,cu13]'` on CUDA 13. Training loads Triton and a
[private subset of FLA](../_vendor/fla/README.md) on demand. No separate FLA
installation is required.

On SM103, use a Triton assembler that supports `sm_103a`. If the bundled
assembler rejects that target, set `TRITON_PTXAS_PATH` to the path of a
compatible `ptxas` executable (tested with CUDA 12.9).

Use BF16 queries, keys and values with head dimension 128 and chunk size 64.
Each device must have fewer than `2**31` value elements. Both `B * HV` and
the number of 64-token chunks must fit within 65,535 per launch. Packed
sequences round up to whole chunks individually.

Pass `safe_gate=True` for log decays in the supported range of approximately
[-5, 0). For raw gate inputs, also pass `use_gate_in_kernel=True`, `A_log`
and a `lower_bound` in that range.

```python
import torch
from cula.kda import chunk_kda

q, k, v = [
    torch.randn(1, 128, 2, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    for _ in range(3)
]
g = -0.01 * torch.rand(q.shape, device="cuda")
beta = torch.rand(q.shape[:-1], device="cuda")
out, _ = chunk_kda(q, k, v, g, beta, safe_gate=True, use_qk_l2norm_in_kernel=True)
out.float().mean().backward()
```

For packed context parallelism, split the flattened sequence into equal contiguous
token ranges across the process group. Build the context on each rank with
`cula.kda.cp.build_cp_context(global_cu_seqlens, group, cu_seqlens_cpu=cpu_offsets)`.
Use the same global int32 offsets on CUDA and CPU. Pass local inputs and
`cp_context=context` to `chunk_kda`. The group exchanges boundary states internally.
See [the distributed recurrence test](../../tests/test_kda_standalone.py) for a complete example.

To shard the boundary merge by value head, set `head_exchange=True` on
**every rank** in the group when building the context.

```python
from cula.kda.cp import build_cp_context

context = build_cp_context(global_cu_seqlens, group, cu_seqlens_cpu=cpu_offsets, head_exchange=True)
```

Each rank receives summaries for its heads, folds them in document order
and returns the boundary states to the ranks that own the tokens. Q, K and V
stay local. Both forward and backward use two all-to-all calls each. With
96 value heads and 64 ranks, ranks alternate between owning one and two
heads without padding. AllGather remains the default and is also used when
there are fewer value heads than ranks. For small groups, benchmark the
extra collective against the reduction in traffic.
