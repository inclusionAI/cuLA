# SPDX-License-Identifier: Apache-2.0

"""Compare fixed-length dense prefill on SM90. Both paths return output and VK state."""

import argparse
import json
import statistics

import torch

from cula.kda.flashkda import cula_kda_prefill
from cula.ops.kda.sm90.relay import RelayPrefill


def capture(run):
    for _ in range(3):
        run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        result = run()
    return graph, result


def bench(heads: int, seed: int) -> dict:
    torch.manual_seed(seed)
    q, k, v, g = [torch.randn((1, 8192, heads, 128), device="cuda", dtype=torch.bfloat16) for _ in range(4)]
    g.mul_(0.65).sub_(1.25)
    beta = torch.randn(q.shape[:-1], device="cuda", dtype=torch.bfloat16)
    log = torch.linspace(-0.4, 0.4, heads, device="cuda")
    bias = torch.full((heads, 128), -2.0, device="cuda")
    state = torch.randn((1, heads, 128, 128), device="cuda") * 0.02
    plan = RelayPrefill(heads, q.device)

    def baseline():
        return cula_kda_prefill(
            q,
            k,
            v,
            g,
            beta,
            A_log=log,
            dt_bias=bias,
            initial_state=state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            use_gate_in_kernel=True,
            safe_gate=True,
            lower_bound=-5.0,
            use_intracard_cp="auto",
        )

    def relay():
        return plan(q, k, v, g, beta, log, bias, state, lower_bound=-5.0)

    graphs = {"auto": capture(baseline), "relay": capture(relay)}
    for graph, _ in graphs.values():
        graph.replay()

    errors = {}
    for name, ref, got in zip(("output", "state"), graphs["auto"][1], graphs["relay"][1], strict=True):
        error = ((got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-8)).item()
        assert error < 0.01, (name, error)
        errors[name] = error

    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples = {name: [] for name in graphs}
    replays = 25
    # Reverse each pair to balance timing order. Discard the first pair.
    for trial in range(18):
        for name in graphs if trial % 2 == 0 else reversed(graphs):
            graph = graphs[name][0]
            graph.replay()
            start.record()
            for _ in range(replays):
                graph.replay()
            end.record()
            end.synchronize()
            if trial >= 2:
                samples[name].append(start.elapsed_time(end) * 1000 / replays)

    median_us = {name: statistics.median(times) for name, times in samples.items()}
    return {
        "heads": heads,
        "seed": seed,
        "relative_l2_vs_auto": errors,
        "samples_us": samples,
        "median_us": median_us,
        "speedup": median_us["auto"] / median_us["relay"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1911, 1912, 1913])
    args = parser.parse_args()
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for seed in args.seeds:
            for heads in (8, 16, 32) if seed % 2 else (32, 16, 8):
                print(json.dumps(bench(heads, seed), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
