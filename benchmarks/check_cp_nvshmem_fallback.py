"""Force NVSHMEM init failure and compare the real NCCL fallback result."""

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
cp._maybe_init_nvshmem = lambda group: False
candidate = cp.chunk_gated_delta_rule_fwd_h_pre_process_overlap(**args)
torch.testing.assert_close(candidate, reference)
dist.barrier()
if rank == 0:
    print(json.dumps(dict(test="forced_init_fallback", world=world, passed=True)))
dist.destroy_process_group()
