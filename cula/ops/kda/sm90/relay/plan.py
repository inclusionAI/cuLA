# SPDX-License-Identifier: Apache-2.0

"""Workspace and launch order for the dense SM90 prefill path."""

from typing import NamedTuple

import torch

TOKENS = 8192
D = 128
CHUNK = 16
TOTAL_TILES = TOKENS // CHUNK

# One map per (segment, head). Keep the grid size stable across head counts.
MAP_COUNT = 128
TAIL_TILES = 4
MIN_LOG_DECAY = 2.0
GATE_LOWER_BOUND = -5.0
SCALE = D**-0.5


def tiles_per_segment(heads: int) -> int:
    """Each head owns MAP_COUNT // heads equal segments of complete tiles."""
    return TOTAL_TILES // (MAP_COUNT // heads)


class _TileBuffers(NamedTuple):
    """Flat, head-major workspaces in the order expected by K1."""

    q_decayed: torch.Tensor
    k_decayed: torch.Tensor
    k_restored: torch.Tensor
    decay: torch.Tensor
    inverse: torch.Tensor
    local_qk: torch.Tensor
    beta: torch.Tensor


class RelayPrefill:
    """One stream-local workspace for a single dense 8192-token request.

    Inputs use BTHD (raw BF16 Q, K, V and gate), raw BF16 beta and FP32
    parameters. Q/K normalization and safe gating are part of the kernel.
    The returned state is the FP32 affine carry in VK order. It can differ
    numerically from a serial BF16 recurrence. Keep this plan and its stream
    alive throughout CUDA graph replay. Never share the workspace concurrently.

    By default, the scan adapts the number of fully compensated tiles to
    the gates. Pass full_compensation=True to compensate every tile.
    """

    def __init__(self, heads: int, device: torch.device, *, full_compensation: bool = False) -> None:
        device = torch.device(device)
        if heads not in (8, 16, 32) or device.type != "cuda":
            raise NotImplementedError("requires 8, 16 or 32 local heads on SM90")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.get_device_capability(device) != (9, 0):
            raise NotImplementedError("requires SM90")
        if torch.cuda.current_device() != device.index or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("prepare outside capture on the active device")
        self.device = device
        self.stream = torch.cuda.current_stream(device)
        self.heads = heads
        self._full_compensation = full_compensation
        self.segments = MAP_COUNT // heads
        self.warmed = False

        def buffer(width, dtype=torch.bfloat16):
            return torch.empty(TOKENS * heads * width, device=device, dtype=dtype)

        self.work = _TileBuffers(
            q_decayed=buffer(D),
            k_decayed=buffer(D),
            # Two equal planes store the high part and residual for the scan.
            k_restored=buffer(2 * D),
            # Append decay scores and a stable launch order.
            decay=torch.empty(TOTAL_TILES * heads * D + 2 * MAP_COUNT, dtype=torch.float32, device=device),
            inverse=buffer(CHUNK),
            local_qk=buffer(CHUNK),
            beta=buffer(1, torch.float32),
        )

        if full_compensation:
            # K1 skips the score kernel in this mode. A zero score always
            # selects all tiles. The TMA stores only address the tile data.
            self.work.decay[-2 * MAP_COUNT : -MAP_COUNT].zero_()

        def states(count):
            return torch.empty((count, heads, D, D), device=device, dtype=torch.float32)

        self.bias = states(self.segments)
        self.transition = states(self.segments)
        self.entries = states(self.segments + 1)

    def _check(self, name: str, tensor: torch.Tensor, shape: tuple[int, ...], dtype: torch.dtype) -> None:
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.shape != shape
            or tensor.device != self.device
            or tensor.dtype != dtype
        ):
            raise ValueError(f"{name} requires {shape}, {dtype}, {self.device}")
        if tensor.requires_grad or not tensor.is_contiguous() or tensor.data_ptr() % 16 or tensor.is_neg() or tensor.is_conj():
            raise ValueError(f"{name} requires aligned contiguous inference storage")

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        initial_state: torch.Tensor,
        *,
        lower_bound: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one inference step. Both return values have separate owned storage."""
        if lower_bound != GATE_LOWER_BOUND:
            raise NotImplementedError("only the safe gate with lower_bound=-5 is supported")
        if torch.cuda.current_device() != self.device.index or self.stream != torch.cuda.current_stream(self.device):
            raise RuntimeError("prepare one plan per stream on the active device")
        if not self.warmed and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("warm the plan outside CUDA graph capture")
        h = self.heads
        for name, tensor in (("q", q), ("k", k), ("v", v), ("g", g)):
            self._check(name, tensor, (1, TOKENS, h, D), torch.bfloat16)
        self._check("beta", beta, (1, TOKENS, h), torch.bfloat16)
        self._check("A_log", A_log, (h,), torch.float32)
        self._check("dt_bias", dt_bias, (h, D), torch.float32)
        self._check("initial_state", initial_state, (1, h, D, D), torch.float32)

        # Import CuTe only on use. The standard cuLA entry points stay independent.
        from cula.ops.kda.sm90.relay.carry import carry
        from cula.ops.kda.sm90.relay.prepare import launch_k1
        from cula.ops.kda.sm90.relay.readout import launch_k2
        from cula.ops.kda.sm90.relay.scan import launch_pre_scan

        out = torch.empty_like(v)
        launch_k1(q, k, g, A_log, dt_bias, beta, self.work, full_compensation=self._full_compensation)
        launch_pre_scan(v, self.work, self.bias, self.transition)

        # The scan stores M transposed. The carry applies S -> S @ M + B.
        carry(initial_state, self.transition, self.bias, self.entries, transposed=True)
        launch_k2(v, self.work, self.entries, out)

        # Copy the terminal state before the next call reuses the workspace.
        self.warmed = True
        return out, self.entries[-1:].clone()
