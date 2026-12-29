"""Exercise CP2 slot reuse across independent CUDA streams."""

import json
import os
import time

import torch
import torch.distributed as dist

from cula._vendor.fla.ops.cp.context import build_cp_context
from cula.kda import cp_overlap as cp

rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
assert world == 2
torch.cuda.set_device(rank)
dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
torch.manual_seed(100 + rank)
k = torch.rand((1, 64, 1, 16), device="cuda") * 0.01
w = torch.rand_like(k) * 0.01
gk = -torch.rand_like(k) * 0.01
u = torch.zeros_like(k)
context = build_cp_context(torch.tensor([0, 64 * world], device="cuda", dtype=torch.int64), dist.group.WORLD)
args = dict(k=k, w=w, u=u, gk=gk, use_exp2=True, context=context, cu_seqlens=context.cu_seqlens)
inputs = [dict(args, u=torch.full_like(u, 0.01 * (step + 1))) for step in range(3)]
references = [cp._fla_chunk_gated_delta_rule_fwd_h_pre_process(**item).clone() for item in inputs]
os.environ.update(
    CULA_CP_OVERLAP="1",
    CULA_CP_COMM_BACKEND="nvshmem",
    CULA_CP_ALLOW_FALLBACK="0",
    CULA_CP_COMM_USE_CURRENT_STREAM="1",
    CULA_CP_NVSHMEM_READY_WAIT="1",
    CULA_CP_NVSHMEM_PRE_BARRIER="0",
    CULA_CP_NVSHMEM_POST_BARRIER="0",
)
stream_s = torch.cuda.Stream()
stream_t = torch.cuda.Stream()
# Compile and allocate both slots before asynchronous reuse under test.
for item in inputs[:2]:
    cp.chunk_gated_delta_rule_fwd_h_pre_process_overlap(**item)
torch.cuda.synchronize()
dist.barrier()
torch.cuda.synchronize()
original_reserve = cp._reserve_nvshmem_slot
slots = []


def record_reserve(**kwargs):
    reservation = original_reserve(**kwargs)
    slots.append(reservation[0])
    return reservation


cp._reserve_nvshmem_slot = record_reserve
if rank == 1:
    time.sleep(0.5)
outputs = []
for index, item in enumerate(inputs):
    with torch.cuda.stream(stream_s if index < 2 else stream_t):
        outputs.append(cp.chunk_gated_delta_rule_fwd_h_pre_process_overlap(**item))
assert len(slots) == 3 and slots[0] == slots[2] and slots[0] != slots[1]
torch.cuda.synchronize()
for output, reference in zip(outputs, references):
    torch.testing.assert_close(output, reference)
dist.barrier()
if rank == 0:
    print(json.dumps(dict(test="cp2_multistream_slot_reuse", slots=slots, passed=True)))
dist.destroy_process_group()
