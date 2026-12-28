"""Check rank-local missing signal APIs after real NVSHMEM initialization."""

import json
import os

import torch
import torch.distributed as dist

from cula._vendor.fla.ops.cp.context import build_cp_context
from cula.kda import cp_overlap as cp

rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
torch.cuda.set_device(rank)
dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
os.environ.update(
    CULA_CP_OVERLAP="1",
    CULA_CP_COMM_BACKEND="nccl",
    CULA_CP_COMM_USE_CURRENT_STREAM="1",
    CULA_CP_NVSHMEM_READY_WAIT="1",
)
torch.manual_seed(42 + rank)
k = torch.rand((1, 64, 1, 16), device="cuda") * 0.01
w, u = torch.rand_like(k) * 0.01, torch.rand_like(k) * 0.01
cu = torch.tensor([0, 64 * world], device="cuda", dtype=torch.int64)
ctx = build_cp_context(cu, dist.group.WORLD)
args = dict(k=k, w=w, u=u, cu_seqlens=ctx.cu_seqlens, context=ctx)
reference = cp.chunk_gated_delta_rule_fwd_h_pre_process_overlap(**args)
assert cp._maybe_init_nvshmem(dist.group.WORLD)
mode = os.environ.get("PROTOCOL_MODE", "buffer-fallback")
missing, policy = mode.split("-")
if rank == 1:
    if missing == "buffer":
        cp._nvshmem_tensor_get_buffer = None
    elif missing == "rma":
        cp._nvshmem_rma = None
    elif missing == "direct":
        cp._NVSHMEM_SIGNAL_OP = None
    else:
        raise ValueError(missing)
os.environ.update(CULA_CP_COMM_BACKEND="nvshmem", CULA_CP_ALLOW_FALLBACK=str(int(policy == "fallback")))
if policy == "strict":
    original_tensor = cp._nvshmem_core.tensor

    def unexpected_allocation(*args, **kwargs):
        raise AssertionError("symmetric allocation before coherent strict refusal")

    cp._nvshmem_core.tensor = unexpected_allocation
    try:
        cp.chunk_gated_delta_rule_fwd_h_pre_process_overlap(**args)
    except RuntimeError as exc:
        assert "requires nvshmem.core.rma" in str(exc)
    else:
        raise AssertionError("every rank must refuse unavailable signal support")
    cp._nvshmem_core.tensor = original_tensor
else:
    for _ in range(2):
        candidate = cp.chunk_gated_delta_rule_fwd_h_pre_process_overlap(**args)
        torch.testing.assert_close(candidate, reference)
    assert cp._NVSHMEM_COMM_CACHE
    for state in cp._NVSHMEM_COMM_CACHE.values():
        assert not state["signal_api_ready"]
        assert not cp._nvshmem_signal_mode_enabled(state, allow_in_graph=True)
        assert state["ready_tensors"] is None and state["ready_buffers"] is None
# This collective also detects a rank-local strict exception or stranded waiter.
dist.barrier()
if rank == 0:
    print(json.dumps(dict(test="rank_local_signal_capability", mode=mode, world=world, passed=True)))
dist.destroy_process_group()
