#!/usr/bin/env python3
# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark Hopper SM90a GDN v1 prefill against FLA chunk_gated_delta_rule.

Covers:
  - ``production``: Qwen3.5/3.8/4 3:1 GVA (Hq=16, Hv=48), TP-sliced 3:1 GVA
    (Hq=4, Hv=12), and packed variable-length serving shapes.
  - ``issue76``: Issue #76 MHA H=64 fixed-length and packed-varlen matrix.
  - ``all``: Both matrices combined.

Compilation and first-call setup are excluded from CUDA-event timing.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.metadata
import json
import math
import pathlib
import platform
import random
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from cula.gdn import (  # noqa: E402
    chunk_gated_delta_rule,
    get_sm90_gdn_prefill_backend,
    get_sm90_gdn_prefill_backend_identity,
)

HEAD_SIZE = 128
VALUE_SIZE = 128
DTYPE = torch.bfloat16


@dataclass(frozen=True)
class BenchmarkRow:
    row_id: str
    lengths: tuple[int, ...]
    q_heads: int
    v_heads: int
    initial_state: bool
    output_final_state: bool
    seed: int

    @property
    def total_tokens(self) -> int:
        return sum(self.lengths)


PRODUCTION_MATRIX: tuple[BenchmarkRow, ...] = (
    BenchmarkRow("qwen-gva3-h16v48-b1-t1024", (1024,), 16, 48, True, True, 7101),
    BenchmarkRow("qwen-gva3-h16v48-b1-t4096", (4096,), 16, 48, True, True, 7102),
    BenchmarkRow("qwen-gva3-h16v48-b1-t8192", (8192,), 16, 48, True, True, 7103),
    BenchmarkRow("qwen-gva3-h16v48-b1-t16384", (16384,), 16, 48, False, True, 7104),
    BenchmarkRow("qwen-gva3-h16v48-b2-t4096", (4096, 4096), 16, 48, True, True, 7105),
    BenchmarkRow(
        "qwen-gva3-h16v48-varlen-n10-t8192",
        (1638, 1280, 1024, 960, 832, 704, 640, 512, 384, 218),
        16,
        48,
        False,
        True,
        7106,
    ),
    BenchmarkRow("qwen-gva3-tp4-h4v12-b1-t8192", (8192,), 4, 12, True, True, 7107),
    BenchmarkRow("qwen-gva3-tp4-h4v12-b1-t16384", (16384,), 4, 12, False, True, 7108),
    BenchmarkRow("qwen-gva3-tp8-h2v6-b1-t8192", (8192,), 2, 6, True, True, 7111),
    BenchmarkRow("qwen-gva3-tp8-h2v6-b1-t16384", (16384,), 2, 6, False, True, 7112),
    BenchmarkRow("mha-h64-b1-t4096", (4096,), 64, 64, False, False, 7109),
    BenchmarkRow("mha-h64-b1-t16384", (16384,), 64, 64, False, False, 7110),
)


def _uniform_seq_lens(num_seqs: int, total_len: int) -> tuple[int, ...]:
    base, rem = divmod(total_len, num_seqs)
    return tuple(base + (i < rem) for i in range(num_seqs))


def _random_seq_lens(num_seqs: int, total_len: int, seed: int) -> tuple[int, ...]:
    rng = random.Random(seed)
    cuts = sorted(rng.sample(range(1, total_len), num_seqs - 1))
    return tuple(end - start for start, end in zip([0, *cuts], [*cuts, total_len]))


def _skewed_seq_lens(num_seqs: int, total_len: int) -> tuple[int, ...]:
    remaining = total_len - num_seqs
    weights = tuple((num_seqs - i) ** 2 for i in range(num_seqs))
    weight_sum = sum(weights)
    lengths = [1 + remaining * w // weight_sum for w in weights]
    lengths[0] += total_len - sum(lengths)
    return tuple(lengths)


def build_issue76_matrix(base_seed: int = 0) -> tuple[BenchmarkRow, ...]:
    rows: list[BenchmarkRow] = []
    for batch_size in (1, 2):
        for seq_len in (512, 1024, 4096, 8192, 16384):
            idx = len(rows)
            rows.append(
                BenchmarkRow(
                    row_id=f"fixed-b{batch_size}-t{seq_len}",
                    lengths=(seq_len,) * batch_size,
                    q_heads=64,
                    v_heads=64,
                    initial_state=False,
                    output_final_state=False,
                    seed=base_seed + idx,
                )
            )
    for num_seqs in (10, 20):
        for total_len in (4096, 8192, 16384):
            for dist in ("uniform", "random", "skewed"):
                idx = len(rows)
                if dist == "uniform":
                    lens = _uniform_seq_lens(num_seqs, total_len)
                elif dist == "random":
                    lens = _random_seq_lens(num_seqs, total_len, base_seed + idx)
                else:
                    lens = _skewed_seq_lens(num_seqs, total_len)
                rows.append(
                    BenchmarkRow(
                        row_id=f"varlen-n{num_seqs}-t{total_len}-{dist}",
                        lengths=lens,
                        q_heads=64,
                        v_heads=64,
                        initial_state=False,
                        output_final_state=False,
                        seed=base_seed + idx,
                    )
                )
    return tuple(rows)


def _tensor_sha256(tensor: torch.Tensor) -> str:
    byte_tensor = tensor.detach().contiguous().view(torch.uint8)
    if byte_tensor.is_cuda:
        byte_tensor = byte_tensor.cpu()
    return hashlib.sha256(memoryview(byte_tensor.numpy())).hexdigest()


def _make_inputs(row: BenchmarkRow, device: torch.device) -> dict[str, torch.Tensor | None]:
    gen = torch.Generator(device="cpu").manual_seed(row.seed)
    q_shape = (row.total_tokens, row.q_heads, HEAD_SIZE)
    v_shape = (row.total_tokens, row.v_heads, VALUE_SIZE)
    gate_shape = (row.total_tokens, row.v_heads)
    offsets = [0]
    for length in row.lengths:
        offsets.append(offsets[-1] + length)
    cpu_inputs: dict[str, torch.Tensor | None] = {
        "q": (torch.randn(q_shape, generator=gen) * 0.05).to(DTYPE),
        "k": (torch.randn(q_shape, generator=gen) * 0.04).to(DTYPE),
        "v": (torch.randn(v_shape, generator=gen) * 0.1).to(DTYPE),
        "g": -torch.rand(gate_shape, generator=gen, dtype=torch.float32) * 0.08,
        "beta": torch.rand(gate_shape, generator=gen, dtype=torch.float32) * 0.5 + 0.1,
        "cu_seqlens": torch.tensor(offsets, dtype=torch.int64),
        "initial_state": None,
    }
    if row.initial_state:
        cpu_inputs["initial_state"] = (
            torch.randn((len(row.lengths), row.v_heads, VALUE_SIZE, HEAD_SIZE), generator=gen, dtype=torch.float32) * 0.01
        )
    return {name: None if t is None else t.to(device=device) for name, t in cpu_inputs.items()}


def _cula_call(inputs: dict[str, torch.Tensor | None], row: BenchmarkRow):
    return chunk_gated_delta_rule(
        inputs["q"],
        inputs["k"],
        inputs["v"],
        g=inputs["g"],
        beta=inputs["beta"],
        scale=HEAD_SIZE**-0.5,
        initial_state=inputs["initial_state"],
        output_final_state=row.output_final_state,
        cu_seqlens=inputs["cu_seqlens"],
    )


def _import_fla_chunk_gdn():
    try:
        from fla.ops.gated_delta_rule.chunk import chunk_gated_delta_rule as fla_chunk_gdn

        return fla_chunk_gdn
    except ModuleNotFoundError as exc:
        if exc.name != "transformers":
            raise
        import types

        for entry in sys.path:
            candidate = pathlib.Path(entry) / "fla"
            if (candidate / "ops" / "gated_delta_rule" / "chunk.py").is_file():
                pkg = types.ModuleType("fla")
                pkg.__path__ = [str(candidate)]
                sys.modules["fla"] = pkg
                from fla.ops.gated_delta_rule.chunk import chunk_gated_delta_rule as fla_chunk_gdn

                return fla_chunk_gdn
        raise


def _fla_call(inputs: dict[str, torch.Tensor | None], row: BenchmarkRow):
    fla_chunk_gdn = _import_fla_chunk_gdn()

    q = inputs["q"]
    k = inputs["k"]
    v = inputs["v"]
    g = inputs["g"]
    beta = inputs["beta"]
    cu_seqlens = inputs["cu_seqlens"]
    assert all(t is not None for t in (q, k, v, g, beta, cu_seqlens))
    out, final_state = fla_chunk_gdn(
        q=q.unsqueeze(0),
        k=k.unsqueeze(0),
        v=v.unsqueeze(0),
        g=g.unsqueeze(0),
        beta=beta.unsqueeze(0),
        scale=HEAD_SIZE**-0.5,
        initial_state=inputs["initial_state"],
        output_final_state=row.output_final_state,
        use_qk_l2norm_in_kernel=False,
        state_v_first=True,
        cu_seqlens=cu_seqlens,
    )
    out = out.squeeze(0)
    if row.output_final_state:
        return out, final_state
    return out


def _normalise_result(result, *, output_final_state: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
    if output_final_state:
        assert isinstance(result, tuple) and len(result) == 2
        return result
    assert isinstance(result, torch.Tensor)
    return result, None


def _measure(
    call: Callable[[], Any],
    *,
    output_final_state: bool,
    warmup: int,
    iterations: int,
    device: torch.device,
) -> tuple[dict[str, Any], tuple[torch.Tensor, torch.Tensor | None]]:
    t0 = time.perf_counter()
    first = call()
    torch.cuda.synchronize(device)
    setup_ms = (time.perf_counter() - t0) * 1000.0
    first_o, first_s = _normalise_result(first, output_final_state=output_final_state)
    first_o = first_o.clone()
    first_s = None if first_s is None else first_s.clone()
    del first

    for _ in range(warmup):
        call()
    torch.cuda.synchronize(device)

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
    for s_ev, e_ev in zip(starts[:-1], ends[:-1]):
        s_ev.record()
        call()
        e_ev.record()
    starts[-1].record()
    last = call()
    ends[-1].record()
    torch.cuda.synchronize(device)

    samples = [float(s_ev.elapsed_time(e_ev)) for s_ev, e_ev in zip(starts, ends)]
    last_o, last_s = _normalise_result(last, output_final_state=output_final_state)
    torch.testing.assert_close(last_o.float(), first_o.float(), rtol=0.015, atol=0.015)
    if first_s is not None and last_s is not None:
        torch.testing.assert_close(last_s.float(), first_s.float(), rtol=0.002, atol=0.005)
    return (
        {
            "setup_ms_excluded": setup_ms,
            "warmup": warmup,
            "iterations": iterations,
            "average_ms": statistics.fmean(samples),
            "median_ms": statistics.median(samples),
            "min_ms": min(samples),
            "max_ms": max(samples),
            "output_sha256": _tensor_sha256(first_o),
        },
        (first_o, first_s),
    )


def _source_identity() -> dict[str, Any]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        commit = None
    return {
        "commit": commit,
        "backend": get_sm90_gdn_prefill_backend(),
        "backend_identity": get_sm90_gdn_prefill_backend_identity(),
    }


def _fla_baseline_metadata() -> dict[str, Any]:
    fn = _import_fla_chunk_gdn()
    fla_mod = sys.modules.get("fla")
    version = getattr(fla_mod, "__version__", None)
    if version is None:
        try:
            version = importlib.metadata.version("flash-linear-attention")
        except importlib.metadata.PackageNotFoundError:
            version = None
    chunk_mod = sys.modules.get("fla.ops.gated_delta_rule.chunk")
    module_path = getattr(chunk_mod, "__file__", None) or getattr(fn, "__module__", None)
    return {"version": version, "module_path": str(module_path) if module_path is not None else None}


def _environment(device: torch.device, *, include_fla: bool = False) -> dict[str, Any]:
    props = torch.cuda.get_device_properties(device)
    env: dict[str, Any] = {
        "captured_at_utc": dt.datetime.now(dt.UTC).isoformat(),
        "hostname": platform.node(),
        "python": sys.version,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cutlass_dsl": importlib.metadata.version("nvidia-cutlass-dsl"),
        "device": device.index,
        "gpu_name": props.name,
        "compute_capability": [props.major, props.minor],
    }
    if include_fla:
        env["fla_baseline"] = _fla_baseline_metadata()
    return env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--matrix", choices=("production", "issue76", "all"), default="production")
    parser.add_argument("--implementation", choices=("product", "both"), default="both")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output", type=pathlib.Path, default=pathlib.Path("gdn-sm90-benchmark.json"))
    parser.add_argument("--list-matrix", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.matrix == "production":
        matrix = PRODUCTION_MATRIX
    elif args.matrix == "issue76":
        matrix = build_issue76_matrix()
    else:
        matrix = PRODUCTION_MATRIX + build_issue76_matrix()

    if args.list_matrix:
        print(json.dumps([asdict(r) for r in matrix], indent=2))
        return
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    if torch.cuda.get_device_capability(device) != (9, 0):
        raise SystemExit(f"GDN prefill requires SM90, got {torch.cuda.get_device_capability(device)}")

    record: dict[str, Any] = {
        "schema": "cula.gdn.sm90.benchmark.v2",
        "status": "RUNNING",
        "source": _source_identity(),
        "environment": _environment(device, include_fla=args.implementation == "both"),
        "rows": [],
    }
    speedups: list[float] = []
    for pos, row in enumerate(matrix, 1):
        print(
            f"[{pos:02d}/{len(matrix):02d}] {row.row_id} (Hq={row.q_heads}, Hv={row.v_heads}, T={row.total_tokens})",
            flush=True,
        )
        inputs = _make_inputs(row, device)
        prod_timing, prod_res = _measure(
            lambda: _cula_call(inputs, row),
            output_final_state=row.output_final_state,
            warmup=args.warmup,
            iterations=args.iterations,
            device=device,
        )
        row_rec: dict[str, Any] = {**asdict(row), "total_tokens": row.total_tokens, "product": prod_timing, "status": "PASS"}
        if args.implementation == "both":
            fla_timing, fla_res = _measure(
                lambda: _fla_call(inputs, row),
                output_final_state=row.output_final_state,
                warmup=args.warmup,
                iterations=args.iterations,
                device=device,
            )
            torch.testing.assert_close(prod_res[0].float(), fla_res[0].float(), rtol=0.015, atol=0.015)
            if row.output_final_state and prod_res[1] is not None and fla_res[1] is not None:
                torch.testing.assert_close(prod_res[1].float(), fla_res[1].float(), rtol=0.002, atol=0.005)
            sp = fla_timing["average_ms"] / prod_timing["average_ms"]
            speedups.append(sp)
            row_rec["fla"] = fla_timing
            row_rec["speedup_over_fla"] = sp
            print(
                f"  cula={prod_timing['average_ms']:.4f} ms  fla={fla_timing['average_ms']:.4f} ms  speedup={sp:.2f}x",
                flush=True,
            )
        else:
            print(f"  cula={prod_timing['average_ms']:.4f} ms", flush=True)
        record["rows"].append(row_rec)

    if speedups:
        record["geomean_speedup_over_fla"] = math.exp(sum(math.log(s) for s in speedups) / len(speedups))
        print(f"Geomean speedup over FLA: {record['geomean_speedup_over_fla']:.3f}x", flush=True)
    record["status"] = "PASS"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"GDN_SM90_BENCHMARK_PASS output={args.output}", flush=True)


if __name__ == "__main__":
    main()
