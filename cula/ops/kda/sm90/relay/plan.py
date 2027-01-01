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
    """Stream-local workspace for a dense window of up to 8192 tokens.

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
        self._warmed_segments: set[int] = set()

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

        # Initialize inactive scores as well. The rank pass reads a full warp
        # even when the last segment has fewer active maps. Full compensation
        # skips the score kernel and keeps all scores zero.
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
        out, terminal = self._window(q, k, v, g, beta, A_log, dt_bias, initial_state)
        return out, terminal.clone()

    def _window(self, q, k, v, g, beta, A_log, dt_bias, initial_state, out=None):
        """Write a dense window. The terminal view is valid until the next launch."""
        if torch.cuda.current_device() != self.device.index or self.stream != torch.cuda.current_stream(self.device):
            raise RuntimeError("prepare one plan per stream on the active device")
        if not isinstance(q, torch.Tensor) or q.ndim != 4 or not 1 <= q.size(1) <= TOKENS:
            raise ValueError("expected one dense window with 1 to 8192 tokens")
        h, tokens = self.heads, q.size(1)
        segment_size = tiles_per_segment(h) * CHUNK
        count = (tokens + segment_size - 1) // segment_size
        if count not in self._warmed_segments and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("warm this segment count outside CUDA graph capture")
        for name, tensor in (("q", q), ("k", k), ("v", v), ("g", g)):
            self._check(name, tensor, (1, tokens, h, D), torch.bfloat16)
        self._check("beta", beta, (1, tokens, h), torch.bfloat16)
        self._check("A_log", A_log, (h,), torch.float32)
        self._check("dt_bias", dt_bias, (h, D), torch.float32)
        self._check("initial_state", initial_state, (1, h, D, D), torch.float32)

        # Import CuTe only on use. The standard cuLA entry points stay independent.
        from cula.ops.kda.sm90.relay.carry import carry
        from cula.ops.kda.sm90.relay.prepare import launch_k1
        from cula.ops.kda.sm90.relay.readout import launch_k2
        from cula.ops.kda.sm90.relay.scan import launch_pre_scan

        if out is None:
            out = torch.empty_like(v)
        launch_k1(q, k, g, A_log, dt_bias, beta, self.work, full_compensation=self._full_compensation)
        launch_pre_scan(v, self.work, self.bias, self.transition)

        # The scan stores M transposed. The carry applies S -> S @ M + B.
        entries = self.entries[: count + 1]
        carry(initial_state, self.transition, self.bias, entries, transposed=True)
        launch_k2(v, self.work, entries, out)

        self._warmed_segments.add(count)
        return out, entries[-1:]

    def _prefill(self, q, k, v, g, beta, a_log, dt_bias, initial_state, output_final_state, out, final_state):
        """Apply an explicit plan at the cuLA boundary. Keep every tail on the same recurrence."""
        from cula.ops.kda.sm90 import fwd

        fwd._validate_inputs(q, k, v, g, beta, a_log, dt_bias, initial_state, final_state, None)
        if q.size(0) != 1 or q.size(2) != self.heads or v.size(2) != self.heads:
            raise NotImplementedError("Relay requires one dense sequence and equal Q/K/V head counts")
        if out is not None:
            fwd._validate_launch_options(v, out, GATE_LOWER_BOUND, True)
            if out.data_ptr() % 16:
                raise ValueError("Relay output must be 16-byte aligned")
        if out is not None or final_state is not None:
            # Do not allow a caller-owned buffer to overwrite a later window.
            sources = [q, k, v, g, beta, a_log, dt_bias, initial_state, *self.work, self.bias, self.transition, self.entries]
            for dst in (out, final_state):
                if dst is None:
                    continue
                if dst.requires_grad or dst.is_neg() or dst.is_conj():
                    raise ValueError("expected writable inference buffers")
                if any(t is not None and torch._C._overlaps(dst, t) for t in sources):
                    raise ValueError("Relay output buffers must not overlap inputs or workspace")
                sources.append(dst)

        state = initial_state
        if state is None:
            state = q.new_zeros((1, self.heads, D, D), dtype=torch.float32)
        if out is None:
            out = torch.empty_like(v)
        for start in range(0, q.size(1), TOKENS):
            stop = start + TOKENS
            inputs = (x[:, start:stop] for x in (q, k, v, g, beta))
            _, terminal = self._window(*inputs, a_log, dt_bias, state, out[:, start:stop])
            if stop < q.size(1):
                # The next carry reuses entries. Preserve its input separately.
                state = terminal.clone()

        if not output_final_state:
            return out, None
        return out, terminal.clone() if final_state is None else final_state.copy_(terminal)
