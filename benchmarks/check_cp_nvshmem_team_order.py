"""Exercise CP4 team collective ordering across distinct slots and CUDA streams."""

import json
import os

import torch
import torch.distributed as dist

from cula._vendor.fla.ops.cp.context import build_cp_context
from cula.kda import cp_overlap as cp

rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
assert world == 4
torch.cuda.set_device(rank)
dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
torch.manual_seed(100 + rank)
k = torch.rand((1, 64, 1, 16), device="cuda") * 0.01
w = torch.rand_like(k) * 0.01
gk = -torch.rand_like(k) * 0.01
u = torch.zeros_like(k)
context = build_cp_context(torch.tensor([0, 64 * world], device="cuda", dtype=torch.int64), dist.group.WORLD)
args = dict(k=k, w=w, u=u, gk=gk, use_exp2=True, context=context, cu_seqlens=context.cu_seqlens)
inputs = [dict(args, u=torch.full_like(u, 0.01 * (step + 1))) for step in range(2)]
references = [cp._fla_chunk_gated_delta_rule_fwd_h_pre_process(**item).clone() for item in inputs]
os.environ.update(
    CULA_CP_OVERLAP="1",
    CULA_CP_COMM_BACKEND="nvshmem",
    CULA_CP_ALLOW_FALLBACK="0",
    CULA_CP_COMM_USE_CURRENT_STREAM="1",
    CULA_CP_NVSHMEM_READY_WAIT="0",
    CULA_CP_NVSHMEM_FUSED_REMOTE_MERGE="1",
    CULA_CP_DIRECT_PRED_FETCH="1",
    CULA_CP_NVSHMEM_DIRECT_STORE="1",
    CULA_CP_NVSHMEM_ENFORCE_VISIBILITY="1",
    CULA_CP_NVSHMEM_PRE_BARRIER="0",
    CULA_CP_NVSHMEM_POST_BARRIER="0",
)
stream_s = torch.cuda.Stream()
stream_t = torch.cuda.Stream()
# Finish default-stream inputs and references before warming caller streams.
torch.cuda.synchronize()
# Warm each stream allocator and both slots before asynchronous submissions.
for item, stream in zip(inputs, (stream_s, stream_t)):
    with torch.cuda.stream(stream):
        cp.chunk_gated_delta_rule_fwd_h_pre_process_overlap(**item)
    stream.synchronize()
dist.barrier()
torch.cuda.synchronize()
original_reserve = cp._reserve_nvshmem_slot
slots = []


def record_reserve(**kwargs):
    reservation = original_reserve(**kwargs)
    slots.append(reservation[0])
    return reservation


cp._reserve_nvshmem_slot = record_reserve
original_fetch = cp._nvshmem_all_gather_into_tensor
fetch_outputs = []


def record_fetch(inp, out, *args, **kwargs):
    # Direct predecessor or fused merge writes fresh per-call final states.
    assert kwargs["input_in_symmetric"]
    assert kwargs["merge_remote_output"] if rank > 1 else kwargs["fetch_last_dim"] == 16
    assert all(out is not cached for cached in cp._AG_HM_CACHE.values())
    fetch_outputs.append(out)
    return original_fetch(inp, out, *args, **kwargs)


cp._nvshmem_all_gather_into_tensor = record_fetch
outputs = []
for index, (item, stream) in enumerate(zip(inputs, (stream_s, stream_t))):
    with torch.cuda.stream(stream):
        if (rank == 0 and index == 0) or (rank == 1 and index == 1):
            torch.cuda._sleep(200_000_000)
        outputs.append(cp.chunk_gated_delta_rule_fwd_h_pre_process_overlap(**item))
assert len(slots) == 2 and slots[0] != slots[1]
if rank:
    assert len(fetch_outputs) == 2 and fetch_outputs[0].data_ptr() != fetch_outputs[1].data_ptr()
torch.cuda.synchronize()
for output, reference in zip(outputs, references):
    torch.testing.assert_close(output, reference)
dist.barrier()
if rank == 0:
    print(json.dumps(dict(test="cp4_team_collective_order", slots=slots, passed=True)))
dist.destroy_process_group()
