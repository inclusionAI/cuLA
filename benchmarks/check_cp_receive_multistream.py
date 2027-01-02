"""Exercise CP4 shared receive storage while caller-stream merge is delayed."""

import json
import os

import torch
import torch.distributed as dist

from cula._vendor.fla.ops.cp import chunk_delta_h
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
    CULA_CP_COMM_BACKEND=os.environ["PROTOCOL_MODE"],
    CULA_CP_NVSHMEM_FUSED_REMOTE_MERGE="0",
    CULA_CP_DIRECT_PRED_FETCH="0",
    CULA_CP_MERGE_IMPL="triton",
    CULA_CP_ALLOW_FALLBACK="0",
    CULA_CP_COMM_USE_CURRENT_STREAM="0",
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
original_merge = chunk_delta_h.merge_fwd_bwd_kernel
receive_addresses = []


class DelayedMerge:
    def __getitem__(self, grid):
        launch = original_merge[grid]

        def run(**kwargs):
            assert kwargs["pre_or_post_num_ranks"] > 1
            receive_addresses.append(kwargs["ag_hm"].data_ptr())
            if len(receive_addresses) == 1:
                torch.cuda._sleep(200_000_000)
            return launch(**kwargs)

        return run


chunk_delta_h.merge_fwd_bwd_kernel = DelayedMerge()
outputs = []
for item, stream in zip(inputs, (stream_s, stream_t)):
    with torch.cuda.stream(stream):
        outputs.append(cp.chunk_gated_delta_rule_fwd_h_pre_process_overlap(**item))
if rank > 1:
    assert len(receive_addresses) == 2 and receive_addresses[0] == receive_addresses[1]
torch.cuda.synchronize()
for output, reference in zip(outputs, references):
    torch.testing.assert_close(output, reference)
dist.barrier()
if rank == 0:
    print(json.dumps(dict(test="cp4_receive_multistream", backend=os.environ["PROTOCOL_MODE"], passed=True)))
dist.destroy_process_group()
