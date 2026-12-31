# Experimental Relay prefill on SM90

`RelayPrefill` runs a dense 8192-token request with FP32 state accumulation.
It is an explicit entry point. Importing or using it leaves the standard
FlashKDA API and its automatic intracard CP policy unchanged.

## Calling the plan

Use one plan per active CUDA stream and warm it up before graph capture.
In eager mode, each call returns tensors with their own storage. To continue
a sequence, pass the returned state to the next call on the same stream.
CUDA Graph replays reuse the captured buffers. Keep the plan and inputs
alive, copy the returned state into the captured state input before continuing,
and clone outputs you need to retain across replays.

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

1. K1 normalizes Q and K in FP32, then computes the decay factors. A
   single BF16 copy of each decayed operand serves both the local products
   and the recurrence. The local Gram matrix and the whole 16-by-16
   triangular solve stay in FP32. Only the finished inverse goes to BF16.
2. The request has 16, 8 or 4 segments for 8, 16 or 32 heads respectively.
   K1 sorts the 128 (segment, head) pairs by the amount of compensation
   needed. The two blocks for a map have adjacent indices in the grid.
   Only the bias block reads V. The two blocks write B and transposed M
   in FP32 at their original indices.
3. The carry applies S[i+1] = S[i] @ M[i] + B[i] in sequence order. Each
   product uses the two BF16 cross terms and the main product with FP32
   accumulation. Only low times low is omitted. All entries stay in FP32.
4. K2 reads each incoming state in parallel, maintains its own FP32
   accumulator and writes BF16 outputs. The final state comes from the
   last FP32 carry, which can differ from the output path after rounding.

### Precision by stage

| Quantity | Computation | Stored value or MMA operand |
| --- | --- | --- |
| Q, K, V and raw gates | BF16 inputs | BF16 |
| Normalization, gate and beta activation, log prefix and exponential | FP32 | FP32 |
| Decayed Q and K, inverse-scaled K, restored K | FP32 | BF16, local residual for inverse-scaled K and optional scan residual for restored K |
| Local Gram L and triangular solve | BF16 dot with FP32 accumulation, then FP32 substitution | L in FP32, finished inverse in BF16 |
| Local attention A and output O | FP32 accumulation | BF16 |
| Prediction, subtraction from V and beta weighting | FP32 accumulation and subtraction | BF16 for the dot, FP32 diagonal correction |
| Corrected write U | FP32 accumulation | BF16 with optional scan residual |
| B, M, initial state, tile states, entries and final state | FP32 | FP32, only MMA copies use BF16 |

For each local Gram product, K1 also uses a BF16 copy of the difference
between the inverse-scaled key and its rounded value. This plane reuses
the log-prefix scratch space and is never written to global memory.
The two products share one FP32 accumulator. Highly correlated keys under
strong updates can still amplify local rounding, even with both corrections.

The input exponent to the inverse key scale cannot exceed 80 with the
specified gate and tile size. The restored key uses the difference of
two log prefixes directly, avoiding a tiny-times-large intermediate.
The scan and K2 form the subtraction in FP32 before rounding the write.
No FP16 operand is used. The CuTe atom named MmaF16BF16Op is instantiated
with BF16 inputs and an FP32 accumulator.

### Why an outlier cannot rescale an earlier write

With a single FP16 scale derived from a segment's largest value, a late
outlier could round an earlier write to zero. Neither the scan nor K2
computes a scale from V. Within a segment, K2 reads the incoming state
and uses the same high key plane regardless of the compensation policy.
That policy only changes the map used to advance to the next segment.

### When to compensate a write

The scan always computes the high-by-high product with FP32 accumulation.
A compensated tile also adds low-key times high-update and high-key times
low-update, in that order, before the main product. K2 uses only the high
key plane. The unit diagonal of the inverse lets both kernels add the input
rounding residual directly to the triangular product. Off-diagonal products
still use rounded inputs.

For each segment and head, K1 first estimates the total negative log decay
over both the first and last 64 tokens, separately for each channel.
It uses the minimum across both windows and all channels.

```text
score = min_d min_{w in {start,end}} sum_{t in w} 5 * sigmoid(exp(A_log) * (g[t,d] + dt_bias[d]))
```

When the score exceeds 2, the estimated direct decay factor in both windows
is below exp(−2) for every channel. Only the last four tiles then use both cross terms.
K1 skips the other low-key stores and the scan skips their loads and products.
All tiles still contribute to the FP32 state. Otherwise the scan compensates
every tile, including when even one channel has a small score.

Checking both ends protects earlier writes when only the tail decays fast.
This heuristic does not bound the full transition when key updates mix
channels or large terms cancel. Use
`RelayPrefill(heads, q.device, full_compensation=True)` to force both
scan corrections on every tile. This keeps the same segmentation and
bypasses the score kernel. K2 still uses the high key plane.

The extra key plane costs two bytes per token, head and key coordinate.
Ordinary BF16 rounding, loss of a small increment in an FP32 addition and
values outside the range of the intermediate formats remain possible.
The prefix tests perturb a single future value, compare the entire preceding
output exactly and check the weak coordinate against FP64 with zero absolute
tolerance. A global norm alone could hide the disappearance of that coordinate.

## Validation

The standard serial and CP paths keep their existing equality tests.
Relay carries the state in FP32 across tiles and composes segment maps.
Both the rounding points and the order of arithmetic differ from serial
BF16, so bitwise agreement with that path is not expected. The separate
reference tests compare Relay to a token-by-token FP64 recurrence.
The reference uses KV layout internally, updates its own state, and checks each
8192-token window in the two 64K cases. Relative L2 limits are 0.005 for output,
0.0015 for ordinary final states, and 0.0035 for the slow-decay states. These
are regression budgets for the included synthetic distributions. Highly
correlated keys can exceed them. The prefix checks require exact equality
of all earlier outputs when only later inputs change.

```bash
python -m pytest -q -m cula_full tests/test_kda_sm90_relay.py tests/test_kda_sm90_relay_fp64.py
python -m pytest -q -m cula_full tests/test_kda_sm90_intracard_cp.py tests/test_kda_sm90_prefill_vs_fla.py tests/test_kda_sm90_prefill_gva.py tests/test_kda_sm90_prescan.py
PYTHONPATH=. python benchmarks/bench_sm90_relay.py --seeds 1911 1912 1913 1991 1992 1993 3017 3018 3019
```

The benchmark compares CUDA Graph replays of both complete paths, including
output and final state. It alternates order, discards a warmup pair, and
reports 16 samples of 25 replays per path. Its comparison to auto CP is a
sanity check. Run the separate tests for FP64 accuracy. The benchmark excludes
compilation, graph setup and model-level work.
