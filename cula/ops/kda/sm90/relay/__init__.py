# SPDX-License-Identifier: Apache-2.0

"""Experimental RelayKDA prefill. No automatic dispatch or change to existing APIs."""

from typing import NamedTuple

import torch

_TOKENS = 8192
_DIM = 128
_TILE = 16
_TILES = _TOKENS // _TILE

# One map per (segment, head). Keep the grid size stable across head counts.
MAP_COUNT = 128
TILES_PER_HEAD_GROUP = _TILES // MAP_COUNT
TAIL_TILES = 4
MIN_LOG_DECAY = 2.0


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

    def __init__(self, heads: int, device: torch.device, *, full_compensation: bool = False):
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
        segments = MAP_COUNT // heads
        self.cuts = torch.arange(0, _TILES + 1, _TILES // segments, dtype=torch.int32, device=device)
        self.order = torch.arange(segments, dtype=torch.int32, device=device)
        self.warmed = False

        def buffer(width, dtype=torch.bfloat16):
            return torch.empty(_TOKENS * heads * width, device=device, dtype=dtype)

        self.work = _TileBuffers(
            q_decayed=buffer(_DIM),
            k_decayed=buffer(_DIM),
            # Two equal planes store the high part and residual for the scan.
            k_restored=buffer(2 * _DIM),
            # Append decay scores and a stable launch order.
            decay=torch.empty(_TILES * heads * _DIM + 2 * MAP_COUNT, dtype=torch.float32, device=device),
            inverse=buffer(_TILE),
            local_qk=buffer(_TILE),
            beta=buffer(1, torch.float32),
        )

        if full_compensation:
            # K1 skips the score kernel in this mode. A zero score always
            # selects all tiles. The TMA stores only address the tile data.
            self.work.decay[-2 * MAP_COUNT : -MAP_COUNT].zero_()

        def states(count):
            return torch.empty((count, heads, _DIM, _DIM), device=device, dtype=torch.float32)

        self.bias = states(segments)
        self.transition = states(segments)
        self.entries = states(segments + 1)

    def _check(self, name, tensor, shape, dtype):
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
        if lower_bound != -5.0:
            raise NotImplementedError("only the safe gate with lower_bound=-5 is supported")
        if torch.cuda.current_device() != self.device.index or self.stream != torch.cuda.current_stream(self.device):
            raise RuntimeError("prepare one plan per stream on the active device")
        if not self.warmed and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("warm the plan outside CUDA graph capture")
        h = self.heads
        for name, tensor in (("q", q), ("k", k), ("v", v), ("g", g)):
            self._check(name, tensor, (1, _TOKENS, h, _DIM), torch.bfloat16)
        self._check("beta", beta, (1, _TOKENS, h), torch.bfloat16)
        self._check("A_log", A_log, (h,), torch.float32)
        self._check("dt_bias", dt_bias, (h, _DIM), torch.float32)
        self._check("initial_state", initial_state, (1, h, _DIM, _DIM), torch.float32)

        # Import CuTe only on use. The standard cuLA entry points stay independent.
        from .carry import carry
        from .prepare import launch_k1
        from .readout import launch_k2
        from .scan import launch_pre_scan

        work = self.work
        out = torch.empty_like(v)
        launch_k1(
            q, k, g, A_log, dt_bias, beta.flatten(), _DIM**-0.5, lower_bound, *work, full_compensation=self._full_compensation
        )

        # The scan stores M transposed. The carry applies S -> S @ M + B.
        launch_pre_scan(
            v,
            work.beta,
            work.k_decayed,
            work.k_restored,
            work.decay,
            work.inverse,
            self.bias,
            self.transition,
            self.cuts,
            total_tiles=_TILES,
            seg_order=self.order,
        )
        carry(initial_state, self.transition, self.bias, self.entries, transposed=True)

        # K2 reads a different entry for each segment. The carry already owns
        # the terminal state. Copy it out so the next call cannot overwrite it.
        launch_k2(
            v,
            work.beta,
            work.q_decayed,
            work.k_decayed,
            work.k_restored,
            work.decay,
            work.inverse,
            work.local_qk,
            out,
            self.cuts,
            initial_state=self.entries,
            final_state=None,
            seq_order=self.order,
        )
        self.warmed = True
        return out, self.entries[-1:].clone()
