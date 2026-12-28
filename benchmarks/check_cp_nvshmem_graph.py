"""Capture CP4 preprocessing after fused eager warmup, then replay changing states."""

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
references = []
for step in range(3):
    u.fill_(0.01 * (step + 1))
    references.append(cp._fla_chunk_gated_delta_rule_fwd_h_pre_process(**args).clone())
torch.cuda.synchronize()
dist.barrier()
os.environ.update(
    CULA_CP_OVERLAP="1",
    CULA_CP_COMM_BACKEND="nvshmem",
    CULA_CP_ALLOW_FALLBACK="0",
    CULA_CP_NVSHMEM_FUSED_REMOTE_MERGE="1",
    CULA_CP_COMM_USE_CURRENT_STREAM="1",
    CULA_CP_NVSHMEM_READY_WAIT="0",
    CULA_CP_NVSHMEM_PRE_BARRIER="0",
    CULA_CP_NVSHMEM_POST_BARRIER="0",
)
for _ in range(2):
    cp.chunk_gated_delta_rule_fwd_h_pre_process_overlap(**args)
torch.cuda.synchronize()
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    output = cp.chunk_gated_delta_rule_fwd_h_pre_process_overlap(**args)
for step in range(3):
    u.fill_(0.01 * (step + 1))
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(output, references[step])
dist.barrier()
if rank == 0:
    print(json.dumps(dict(test="cp4_fused_warmup_graph", replays=3, passed=True)))
dist.destroy_process_group()
