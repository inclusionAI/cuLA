import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cula.kda import cp_overlap

REPO_ROOT = Path(__file__).resolve().parents[1]


def _json_payload(stdout: str) -> dict:
    for line in reversed(stdout.splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    raise AssertionError(f"No JSON result found in output:\n{stdout}")


@pytest.mark.parametrize("context", [None, SimpleNamespace(group=object())])
def test_cp_overlap_is_disabled_by_default(monkeypatch, context):
    monkeypatch.delenv("CULA_CP_OVERLAP", raising=False)
    expected = object()

    def vendor(**kwargs):
        assert kwargs["context"] is context
        return expected

    def forbidden(*args, **kwargs):
        raise AssertionError("disabled overlap must bypass distributed calls")

    monkeypatch.setattr(cp_overlap, "_fla_chunk_gated_delta_rule_fwd_h_pre_process", vendor)
    monkeypatch.setattr(torch.distributed, "get_rank", forbidden)
    monkeypatch.setattr(torch.distributed, "get_world_size", forbidden)

    result = cp_overlap.chunk_gated_delta_rule_fwd_h_pre_process_overlap(
        k=None,
        w=None,
        u=None,
        context=context,
    )

    assert not cp_overlap._cp_overlap_enabled()
    assert result is expected


@pytest.mark.skipif(
    os.getenv("CULA_RUN_NVSHMEM_TESTS") != "1",
    reason="Set CULA_RUN_NVSHMEM_TESTS=1 to run the NVSHMEM integration test",
)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Two GPUs are required")
@pytest.mark.parametrize("world_size", [2, 4])
def test_nvshmem_predecessor_handoff_matches_fla_forward_and_backward(world_size):
    pytest.importorskip("nvshmem.core")
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"{world_size} GPUs are required")
    env = os.environ.copy()
    env.update(
        {
            "CUDA_DEVICE_MAX_CONNECTIONS": "1" if world_size == 2 else "2",
            "CULA_CP_COMM_USE_CURRENT_STREAM": "1",
            "CULA_CP_NVSHMEM_DIRECT_STORE_CONN1_ONLY": "0",
            "CULA_CP_NVSHMEM_FUSED_REMOTE_MERGE": "1",
            "CULA_CP_NVSHMEM_READY_WAIT": "1" if world_size == 2 else "0",
            "NVSHMEM_DISABLE_CUDA_VMM": env.get("NVSHMEM_DISABLE_CUDA_VMM", "1"),
            "NVSHMEM_SYMMETRIC_SIZE": "256M",
            "NVSHMEM_IB_ENABLE": "0",
        }
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={world_size}",
            "benchmarks/check_cp_predecessor_nvshmem.py",
            f"--world-size={world_size}",
            "--sequence-length=1024",
            "--heads=4",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stderr[-4000:]
    assert _json_payload(completed.stdout)["passed"]


@pytest.mark.skipif(
    os.getenv("CULA_RUN_NVSHMEM_TESTS") != "1",
    reason="Set CULA_RUN_NVSHMEM_TESTS=1 to run the NVSHMEM protocol regressions",
)
@pytest.mark.parametrize(
    ("world_size", "entry", "mode"),
    [
        (2, "check_cp_nvshmem_protocol.py", "ready"),
        (4, "check_cp_nvshmem_protocol.py", "fused"),
        (4, "check_cp_nvshmem_graph.py", "graph"),
        (4, "check_cp_nvshmem_graph.py", "graph-nccl"),
        (4, "check_cp_receive_multistream.py", "nccl"),
        (4, "check_cp_receive_multistream.py", "nvshmem"),
        (2, "check_cp_nvshmem_graph.py", "graph-signal"),
        (2, "check_cp_nvshmem_multistream.py", "multistream"),
        (4, "check_cp_nvshmem_team_order.py", "team-order"),
        *[
            (2, "check_cp_nvshmem_signal_capability.py", f"{missing}-{policy}")
            for missing in ("buffer", "rma", "direct")
            for policy in ("fallback", "strict")
        ],
        (2, "check_cp_nvshmem_fallback.py", "fallback"),
        (2, "check_cp_nvshmem_fallback.py", "prepare"),
        (2, "check_cp_nvshmem_fallback.py", "init"),
        (4, "check_cp_nvshmem_fallback.py", "cached"),
    ],
)
def test_nvshmem_protocol_regressions(world_size, entry, mode):
    pytest.importorskip("nvshmem.core")
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"{world_size} GPUs are required")
    env = os.environ.copy()
    env.update(
        CUDA_DEVICE_MAX_CONNECTIONS="1",
        NVSHMEM_DISABLE_CUDA_VMM="1",
        NVSHMEM_SYMMETRIC_SIZE="256M",
        NVSHMEM_IB_ENABLE="0",
        PROTOCOL_MODE=mode,
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={world_size}",
            f"benchmarks/{entry}",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert completed.returncode == 0, completed.stderr[-4000:]
    assert _json_payload(completed.stdout)["passed"]
