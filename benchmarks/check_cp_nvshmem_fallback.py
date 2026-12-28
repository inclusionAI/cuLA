"""Check rank-local initialization failures using real NCCL coordination."""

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
torch.manual_seed(42 + rank)
k = torch.rand((1, 64, 1, 16), device="cuda") * 0.01
w = torch.rand_like(k) * 0.01
u = torch.rand_like(k) * 0.01
cu = torch.tensor([0, 64 * world], device="cuda", dtype=torch.int64)
ctx = build_cp_context(cu, dist.group.WORLD)
args = dict(k=k, w=w, u=u, cu_seqlens=ctx.cu_seqlens, context=ctx)
os.environ.update(CULA_CP_OVERLAP="1", CULA_CP_COMM_BACKEND="nccl", CULA_CP_COMM_USE_CURRENT_STREAM="1")
reference = cp.chunk_gated_delta_rule_fwd_h_pre_process_overlap(**args)
os.environ.update(CULA_CP_COMM_BACKEND="nvshmem", CULA_CP_ALLOW_FALLBACK="1")
mode = os.environ.get("PROTOCOL_MODE", "unavailable")
injected = False
if mode == "cached":
    assert world == 4
    assert cp._maybe_init_nvshmem(dist.group.WORLD)
    candidate_group = dist.new_group(ranks=list(range(world)))
    candidate_context = build_cp_context(cu, candidate_group)
    args["context"] = candidate_context
    args["cu_seqlens"] = candidate_context.cu_seqlens
    original_compatibility = cp._nvshmem_can_init

    def rank_local_compatibility(group):
        global injected
        if group is candidate_group:
            injected = True
            # Emulate the old rank-local result for the order [0, 2, 1, 3].
            return rank in (0, 3)
        return original_compatibility(group)

    cp._nvshmem_can_init = rank_local_compatibility
elif mode == "prepare":
    if rank == 0:

        def fail_uid():
            global injected
            injected = True
            raise RuntimeError("injected UID preparation failure")

        cp._nvshmem_core.get_unique_id = fail_uid
elif mode == "init":
    # Simulate a returned provider failure; keep the real NCCL outcome vote.
    def init_result(**kwargs):
        global injected
        injected = True
        if rank == 1:
            raise RuntimeError("injected initialization failure")

    def unexpected_barrier(**kwargs):
        raise AssertionError("NVSHMEM barrier entered after partial initialization")

    cp._nvshmem_core.init = init_result
    cp._nvshmem_core.barrier_all = unexpected_barrier
else:
    if rank == 1:
        cp._nvshmem_core = None

if mode == "init":
    try:
        cp.chunk_gated_delta_rule_fwd_h_pre_process_overlap(**args)
    except RuntimeError as exc:
        assert "initialization failed on at least one rank" in str(exc)
    else:
        raise AssertionError("partial initialization must stop every rank")
    assert injected
else:
    candidate = cp.chunk_gated_delta_rule_fwd_h_pre_process_overlap(**args)
    torch.testing.assert_close(candidate, reference)
    if mode == "cached":
        assert injected and cp._NVSHMEM_INIT_OK
    else:
        assert not cp._NVSHMEM_INIT_ATTEMPTED
    if mode == "prepare" and rank == 0:
        assert injected
dist.barrier()
if rank == 0:
    print(json.dumps(dict(test="rank_local_init_failure", mode=mode, world=world, passed=True)))
dist.destroy_process_group()
