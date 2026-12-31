# Experimental Relay prefill on SM90

`RelayPrefill` runs a dense 8192-token request with FP32 state accumulation.
It is an explicit entry point. Importing or using it leaves the standard
FlashKDA API and its automatic intracard CP policy unchanged.

## Calling the plan

Use one plan per active CUDA stream. Prepare it and run a warmup call before
graph capture. Keep the inputs and plan alive during graph replay. The two
returned tensors have their own storage. When continuing a sequence, pass
the returned state to the next call in the same stream.

```python
import torch

from cula.ops.kda.sm90.relay import RelayPrefill

with torch.inference_mode():
    heads = q.shape[2]
    plan = RelayPrefill(heads, q.device)
    state = torch.zeros((1, heads, 128, 128), device=q.device, dtype=torch.float32)
    out, state = plan(q, k, v, g, beta, A_log, dt_bias, state, lower_bound=-5.0)
```

| Argument | Shape | Type |
| --- | --- | --- |
| q, k, v, raw g | (1, 8192, H, 128) | BF16 |
| raw beta | (1, 8192, H) | BF16 |
| A_log | (H,) | FP32 |
| dt_bias | (H, 128) | FP32 |
| initial state and returned state | (1, H, 128, 128) in V,K order | FP32 |
| output | (1, 8192, H, 128) | BF16 |

H is 8, 16 or 32. All tensors must be contiguous, aligned to 16 bytes,
on the active SM90 device and free of gradient tracking. The plan normalizes
Q/K internally, uses a scale of `128**-0.5` and requires the safe gate with
lower bound −5. Pass an explicit zero state for a fresh sequence. Use the
standard API for other shapes, packed sequences, grouped value heads or
other gate conventions.

## Computation

1. K1 prepares 16-token tiles. The local triangular products round normalized
   Q/K to BF16 before decay. The recurrence workspace retains the unrounded
   normalized values until conversion to FP16. The decay gate uses the
   tanh form for inputs at least −6 and a reciprocal exponential form on
   the negative tail to avoid cancellation near −1.
2. The scan partitions the request into eight segments. Two blocks per head
   and segment compute the affine terms B and M independently. Only B reads V.
3. The carry applies `S[i+1] = S[i] @ M[i] + B[i]` in VK order. It accumulates
   three BF16 products in FP32, using the high part and residual of each input.
   The low-by-low product is omitted. The last entry supplies the returned state.
4. K2 starts from each segment's entry and writes the outputs in parallel.
   It keeps its state in FP32 across tiles. Matrix operands still use lower
   precision, so the returned state is an approximation to a serial recurrence.

### Keeping FP16 operands in range

K2 and the bias scan accumulate in FP32, but Tensor Core operands narrow to
FP16. For example, an incoming state of 65536 used to become infinity before
a multiply by a zero key. A large V could also overflow the scan residual.

K1 records four partial maxima of |V| per tile while loading the gate.
Each compute warp reduces the peaks of the 64 tiles in its segment. K2
also includes the maximum absolute entry of its own state fragment. For
a peak p below 512 the scale is one. Otherwise we divide by a power of two
that brings p into [256, 512). We apply the same divisor to V and the
incoming state. Both the residual and the update are linear in these two
inputs for fixed K, decay and beta. The scan restores B to its original
units before the carry. K2 restores its output before the BF16 store.
M is independent of both inputs and needs no scaling.

For a normalized key and a write strength in [0, 1], one exact token update
increases the squared norm of a state row by at most the squared value for
that row. With at most 128 initial entries and 1024 writes, bounding each
scaled input by 512 leaves room for the state and residual in FP16.
This estimate guides the choice of scale. It does not bound rounding error.
Very small updates in a segment with large outliers can still underflow.
The inputs, FP32 intermediates, BF16 carry operands and returned output
must be representable in their respective formats. The scale is computed
on device on every replay, without a host read or an extra kernel launch.

## Validation

Existing serial/CP compatibility tests keep their own criteria. The separate
reference tests compare this numerical mode to a token-by-token FP64 recurrence.
The reference uses KV layout internally, updates its own state, and checks each
8192-token window in the two 64K cases. Relative L2 limits are 0.005 for output,
0.0015 for ordinary final states, and 0.0035 for the slow-decay states. These
are regression budgets for the included synthetic distributions, not accuracy
guarantees for arbitrary inputs. Differences from the serial BF16 result can
exceed its usual peak tolerance.

```bash
python -m pytest -q -m cula_full tests/test_kda_sm90_relay.py tests/test_kda_sm90_relay_fp64.py
python -m pytest -q -m cula_full tests/test_kda_sm90_intracard_cp.py tests/test_kda_sm90_prefill_vs_fla.py tests/test_kda_sm90_prefill_gva.py tests/test_kda_sm90_prescan.py
python benchmarks/bench_sm90_relay.py --seeds 1911 1912 1913 1991 1992 1993
```

The benchmark compares CUDA Graph replays of both complete paths, including
output and final state. It alternates order, discards a warmup pair, and
reports 16 samples of 25 replays per path. Its comparison to auto CP is a
sanity check. Run the separate tests for FP64 accuracy. The benchmark excludes
compilation, graph setup and model-level work.
