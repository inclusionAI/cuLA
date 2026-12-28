"""Bounded real-device regression for delayed reader and fused completion."""

import json
import os
import time

import torch
import torch.distributed as dist

from cula.kda import cp_overlap as cp


def peer_state(peer, step, *, device):
    # Integer-exact, noncommuting transforms expose recurrence order errors.
    h = torch.arange(256, device=device, dtype=torch.float32).reshape(1, 16, 16) % 16
    h = h + 10 * step + peer
    m = torch.eye(16, device=device) * (peer + 1)
    m[peer % 16, (peer + 1) % 16] = 1
    return h, m[None]


rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
torch.cuda.set_device(rank)
dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
os.environ.update(CULA_CP_COMM_BACKEND="nvshmem", CULA_CP_ALLOW_FALLBACK="0")
assert cp._maybe_init_nvshmem(dist.group.WORLD)
stream = torch.cuda.current_stream()
shape = (1, 16, 32)
mode = os.environ.get("PROTOCOL_MODE", "ready")
os.environ["CULA_CP_NVSHMEM_READY_WAIT"] = "1" if mode == "ready" else "0"
os.environ["CULA_CP_NVSHMEM_POST_BARRIER"] = "1" if mode == "fused" else "0"
os.environ["CULA_CP_NVSHMEM_PRE_BARRIER"] = "0"
use_fused = mode == "fused" and rank > 1
for step in range(4):
    if rank == 1 and step == 1:
        time.sleep(0.5)
    slot, inp, epoch = cp._reserve_nvshmem_slot(shape=shape, dtype=torch.float32, group=dist.group.WORLD)
    if mode == "ready":
        state = cp._get_or_create_nvshmem_cache(shape=shape, dtype=torch.float32, group=dist.group.WORLD)
        assert cp._nvshmem_signal_mode_enabled(state, allow_in_graph=True), "signal mode must execute"

    local_h, local_m = peer_state(rank, step, device="cuda")
    inp[..., :16].copy_(local_h)
    inp[..., 16:].copy_(local_m)
    out = torch.empty((1, 1, 16, 16) if use_fused else (world, *shape), device="cuda")
    if rank == 0:
        cp._nvshmem_publish_only(
            inp,
            dist.group.WORLD,
            stream,
            signal_target_peers=list(range(1, world)),
            reserved_slot=slot,
            reserved_epoch=epoch,
            input_in_symmetric=True,
        )
    else:
        cp._nvshmem_all_gather_into_tensor(
            inp,
            out,
            dist.group.WORLD,
            stream,
            fetch_peers=list(range(rank)),
            signal_target_peers=list(range(rank + 1, world)),
            reserved_slot=slot,
            reserved_epoch=epoch,
            input_in_symmetric=True,
            merge_remote_output=use_fused,
        )
    torch.cuda.synchronize()
    if rank:
        if use_fused:
            # Keep reference matmul on CPU to avoid lazy cuBLAS initialization
            # while other ranks enter the next NVSHMEM barrier.
            expected = torch.zeros((1, 16, 16), dtype=torch.float32)
            for peer in range(rank):
                peer_h, peer_m = peer_state(peer, step, device="cpu")
                expected = peer_m @ expected + peer_h
            torch.testing.assert_close(out.cpu(), expected[None], rtol=0, atol=0)
        else:
            for peer in range(rank):
                peer_h, peer_m = peer_state(peer, step, device="cpu")
                torch.testing.assert_close(out[peer, ..., :16].cpu(), peer_h, rtol=0, atol=0)
                torch.testing.assert_close(out[peer, ..., 16:].cpu(), peer_m, rtol=0, atol=0)
dist.barrier()
if rank == 0:
    print(
        json.dumps(
            dict(
                test="gpu_protocol",
                mode=mode,
                world=world,
                distinct_steps=3,
                signal_mode=mode == "ready",
                pre_barrier=False,
                post_barrier=mode == "fused",
                passed=True,
            )
        )
    )
dist.destroy_process_group()
