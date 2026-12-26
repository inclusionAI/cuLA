# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Intracard split-sequence context parallelism for Hopper SM90a GDN2 prefill.

Exploits the linearity of the GDN2 recurrence in state space ``[V, K]``:
    ``S_end(S_0) = S_0 @ M_seg + S_loc(0)``
where ``M_seg`` (``[Hq, 128, 128]`` FP32, Q-head-only) is computed by running
the pure-WGMMA K2 kernel with ``initial_state = I_K`` and ``v = w = 0``, reusing
the SAME K1 workspace produced by a single chunk-parallel K1 pass.
"""

from __future__ import annotations

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import torch

from . import CHUNK_SIZE, HEAD_SIZE, VALUE_SIZE, CPMode, NotSplittableError

_AUTO_MIN_TOKENS = 4096
_CP_CACHE_LIMIT = 16
_AUX_STREAMS: dict[int, torch.cuda.Stream] = {}
_EYE_CACHE: dict[tuple[int, int, int], torch.Tensor] = {}
_ZERO_VW_CACHE: dict[tuple[int, int, int], torch.Tensor] = {}
_META_CACHE: dict[tuple[int, int, int, int], dict[str, object]] = {}


def clear_cp_caches() -> None:
    """Release eager CP tensors and auxiliary stream references."""
    _EYE_CACHE.clear()
    _ZERO_VW_CACHE.clear()
    _META_CACHE.clear()
    _AUX_STREAMS.clear()


def _cache_key(device: torch.device, *shape: int) -> tuple[int, ...] | None:
    # Only the producer stream can reuse asynchronously initialized tensors.
    if torch.cuda.is_current_stream_capturing():
        return None
    stream = torch.cuda.current_stream(device)
    return (stream.device.index, stream.cuda_stream, *shape)


def _cache_put(cache: dict, key: tuple[int, ...], value: object) -> None:
    if len(cache) >= _CP_CACHE_LIMIT and key not in cache:
        cache.clear()
    cache[key] = value


@dataclass(frozen=True)
class IntracardCPPlan:
    """Resolved Split-T context-parallel execution plan."""

    num_partitions: int
    total_chunks: int
    seg_chunks: tuple[int, ...]
    bounds: tuple[int, ...]


def plan_intracard_cp(
    *,
    total_tokens: int,
    num_sequences: int,
    num_q_heads: int,
    num_v_heads: int,
    sm_count: int,
    mode: CPMode,
    is_capturing: bool,
) -> IntracardCPPlan | None:
    """Resolve whether to execute intracard split-sequence context parallelism."""
    if mode is CPMode.OFF:
        return None

    total_chunks = (total_tokens + CHUNK_SIZE - 1) // CHUNK_SIZE

    if mode is CPMode.FORCE:
        if num_sequences != 1:
            raise NotSplittableError(
                f"GDN2 intracard CP requires num_sequences == 1, got {num_sequences}",
            )
        if total_chunks < 2:
            raise NotSplittableError(
                f"GDN2 intracard CP requires at least 2 chunks (> {CHUNK_SIZE} tokens), got {total_tokens} tokens",
            )
        target_p = max(2, min(10, sm_count // max(num_v_heads, 1)))
        num_partitions = min(total_chunks, target_p)
    else:
        # CPMode.AUTO: engage only when single-sequence recurrence under-fills SMs
        # and intracard CP beats serial two-stage execution (e.g. Hv <= 8, T >= 4096).
        if is_capturing or num_sequences != 1:
            return None
        if total_tokens < _AUTO_MIN_TOKENS or total_chunks < 8:
            return None
        if num_v_heads * 8 > sm_count:
            return None
        if total_tokens >= 24576:
            target_p = min(10, max(4, sm_count // max(num_v_heads, 1) + 1))
        elif total_tokens >= 12288:
            target_p = min(8, max(4, sm_count // max(num_v_heads, 1)))
        else:
            target_p = 4
        num_partitions = min(total_chunks // 2, target_p)
        if num_partitions < 2:
            return None

    base_c, rem_c = divmod(total_chunks, num_partitions)
    seg_chunks = [0]
    for i in range(num_partitions):
        seg_chunks.append(seg_chunks[-1] + base_c + (1 if i < rem_c else 0))
    bounds = [min(total_tokens, sc * CHUNK_SIZE) for sc in seg_chunks]
    bounds[-1] = total_tokens
    return IntracardCPPlan(
        num_partitions=num_partitions,
        total_chunks=total_chunks,
        seg_chunks=tuple(seg_chunks),
        bounds=tuple(bounds),
    )


def _get_aux_stream(device: torch.device) -> torch.cuda.Stream:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _AUX_STREAMS.get(idx)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _AUX_STREAMS[idx] = stream
    return stream


def _get_eye(device: torch.device, n_mid: int, num_q_heads: int) -> torch.Tensor:
    key = _cache_key(device, num_q_heads)
    eye = None if key is None else _EYE_CACHE.get(key)
    if eye is None or eye.shape[0] < n_mid:
        eye_1 = torch.eye(HEAD_SIZE, dtype=torch.float32, device=device)
        eye = eye_1.view(1, 1, VALUE_SIZE, HEAD_SIZE).expand(n_mid, num_q_heads, VALUE_SIZE, HEAD_SIZE).contiguous()
        if key is not None:
            _cache_put(_EYE_CACHE, key, eye)
    return eye[:n_mid]


def _get_zero_vw(device: torch.device, t_mid: int, num_q_heads: int) -> torch.Tensor:
    key = _cache_key(device, num_q_heads)
    buf = None if key is None else _ZERO_VW_CACHE.get(key)
    if buf is None or buf.shape[0] < t_mid:
        buf = torch.zeros((t_mid, num_q_heads, VALUE_SIZE), dtype=torch.bfloat16, device=device)
        if key is not None:
            _cache_put(_ZERO_VW_CACHE, key, buf)
    return buf[:t_mid]


def _get_plan_meta(device: torch.device, plan: IntracardCPPlan) -> dict[str, object]:
    key = _cache_key(device, plan.bounds[-1], plan.num_partitions)
    meta = None if key is None else _META_CACHE.get(key)
    if meta is not None:
        return meta

    p = plan.num_partitions
    bounds = plan.bounds
    # Mirror plan_intracard_cp on device, including uneven partitions and a
    # partial last chunk. Capture must not depend on copies from host lists.
    base, rem = divmod(plan.total_chunks, p)
    i = torch.arange(p + 1, dtype=torch.int32, device=device)
    chunks = i * base + i.clamp_max(rem)
    tokens = (chunks.to(torch.int64) * CHUNK_SIZE).clamp_max_(bounds[-1])
    cu_p1 = tokens[:p]
    so_p1 = chunks[:p]

    s_mid, e_mid = bounds[1], bounds[p - 1]
    s_p2 = s_mid
    cu_p2 = tokens[1:] - s_p2
    # K2 expects aligned, absolute chunk offsets into the original K1 slab.
    so_p2 = chunks[1:].clone()
    cu_mid = cu_p2[:-1] if p > 2 else None
    so_mid = so_p2[:-1] if p > 2 else None
    # Index vector for Pass 1A when an initial_state is present:
    # segment 0 reads the caller's initial state slot (0 or caller slot),
    # segments 1..P-2 use sentinel -1 (zero initial state).
    p1_zero_tail_idx = torch.full((p - 1,), -1, dtype=torch.int32, device=device)
    p1_zero_tail_idx[:1].zero_()

    meta = {
        "cu_p1": cu_p1,
        "so_p1": so_p1,
        "cu_mid": cu_mid,
        "so_mid": so_mid,
        "s_mid": s_mid,
        "e_mid": e_mid,
        "cu_p2": cu_p2,
        "so_p2": so_p2,
        "s_p2": s_p2,
        "p1_zero_tail_idx": p1_zero_tail_idx,
    }
    if key is not None:
        _cache_put(_META_CACHE, key, meta)
    return meta


def run_intracard_cp(
    *,
    v: torch.Tensor,
    w: torch.Tensor,
    ws: tuple[torch.Tensor, ...],
    output: torch.Tensor,
    initial_state: torch.Tensor | None,
    output_state: torch.Tensor | None,
    initial_state_indices: torch.Tensor | None,
    final_state_indices: torch.Tensor | None,
    num_q_heads: int,
    num_v_heads: int,
    total_tokens: int,
    scale: float,
    strided_inputs: bool,
    plan: IntracardCPPlan,
    sm_count: int,
    compile_k2_fn,
) -> None:
    """Execute intracard split-sequence CP consuming already-computed Stage 1 workspaces."""
    device = v.device
    main_s = torch.cuda.current_stream(device)
    main_cu = cuda.CUstream(main_s.cuda_stream)
    is_capturing = torch.cuda.is_current_stream_capturing()

    p = plan.num_partitions
    tc = plan.total_chunks
    n_p1 = p - 1
    n_mid = p - 2
    gva = num_v_heads // num_q_heads
    meta = _get_plan_meta(device, plan)
    ws_q_bar, ws_erase_bar, ws_key_tail, ws_aqk, ws_akk, ws_gs_delta, ws_gamma_end = ws

    cu_p1 = meta["cu_p1"]
    so_p1 = meta["so_p1"]
    s_p2 = meta["s_p2"]
    cu_p2 = meta["cu_p2"]
    so_p2 = meta["so_p2"]
    t_p1 = plan.bounds[p - 1]

    # Pass 1A: segments 0..P-2.
    # Segment 0 uses caller's initial_state (with sentinel -1 for segments 1..P-2).
    has_init = initial_state is not None
    if has_init:
        if initial_state_indices is not None:
            p1_init_idx = torch.full((n_p1,), -1, dtype=initial_state_indices.dtype, device=device)
            p1_init_idx[0:1].copy_(initial_state_indices[0:1])
        else:
            p1_init_idx = meta["p1_zero_tail_idx"]
        use_p1_init_idx = True
        p1_init_tensor = initial_state
    else:
        p1_init_idx = cu_p1
        use_p1_init_idx = False
        p1_init_tensor = output

    v_p1 = v[:t_p1]
    w_p1 = w[:t_p1]
    o_p1 = output[:t_p1]
    states_p1 = torch.empty((n_p1, num_v_heads, VALUE_SIZE, HEAD_SIZE), dtype=torch.float32, device=device)

    use_v64_p1 = n_p1 * num_v_heads * 2 <= sm_count
    k2_p1 = compile_k2_fn(
        v_p1,
        w_p1,
        ws,
        cu_p1,
        so_p1,
        p1_init_idx,
        cu_p1,
        p1_init_tensor,
        o_p1,
        states_p1,
        n_p1,
        num_q_heads,
        num_v_heads,
        t_p1,
        tc,
        scale,
        has_initial_state=has_init,
        store_final_state=True,
        use_v64=use_v64_p1,
        single_sequence=False,
        use_lpt32=False,
        use_init_idx=use_p1_init_idx,
        use_final_idx=False,
        strided_inputs=strided_inputs,
        stream=main_cu,
    )

    if n_mid > 0:
        cu_mid = meta["cu_mid"]
        so_mid = meta["so_mid"]
        t_mid = meta["e_mid"] - meta["s_mid"]
        eye_k = _get_eye(device, n_mid, num_q_heads)
        zvw = _get_zero_vw(device, t_mid, num_q_heads)
        dout = torch.empty((t_mid, num_q_heads, VALUE_SIZE), dtype=torch.bfloat16, device=device)
        m_mid = torch.empty((n_mid, num_q_heads, VALUE_SIZE, HEAD_SIZE), dtype=torch.float32, device=device)
        use_v64_mid = n_mid * num_q_heads * 2 <= sm_count
        aux_s = main_s if is_capturing else _get_aux_stream(device)
        aux_cu = main_cu if is_capturing else cuda.CUstream(aux_s.cuda_stream)
        k2_mid = compile_k2_fn(
            zvw,
            zvw,
            ws,
            cu_mid,
            so_mid,
            cu_mid,
            cu_mid,
            eye_k,
            dout,
            m_mid,
            n_mid,
            num_q_heads,
            num_q_heads,
            t_mid,
            tc,
            scale,
            has_initial_state=True,
            store_final_state=True,
            use_v64=use_v64_mid,
            single_sequence=False,
            use_lpt32=False,
            use_init_idx=False,
            use_final_idx=False,
            strided_inputs=False,
            stream=aux_cu,
        )
        if not is_capturing:
            aux_s.wait_stream(main_s)
            # All seven workspace views share ws_q_bar's allocation.
            for tensor in (ws_q_bar, eye_k, zvw, cu_mid, so_mid, dout, m_mid):
                tensor.record_stream(aux_s)

    # Launch Pass 1A on main_stream
    k2_p1(
        v_p1,
        w_p1,
        ws_q_bar,
        ws_erase_bar,
        ws_key_tail,
        ws_aqk,
        ws_akk,
        ws_gs_delta,
        ws_gamma_end,
        cu_p1,
        so_p1,
        p1_init_idx,
        cu_p1,
        p1_init_tensor,
        o_p1,
        states_p1,
        n_p1,
        num_q_heads,
        num_v_heads,
        t_p1,
        tc,
        scale,
        main_cu,
    )

    # Launch Pass 1B (Hq-only M_seg) concurrently on aux_stream (or sequentially if capturing)
    if n_mid > 0:
        if is_capturing:
            k2_mid(
                zvw,
                zvw,
                ws_q_bar,
                ws_erase_bar,
                ws_key_tail,
                ws_aqk,
                ws_akk,
                ws_gs_delta,
                ws_gamma_end,
                cu_mid,
                so_mid,
                cu_mid,
                cu_mid,
                eye_k,
                dout,
                m_mid,
                n_mid,
                num_q_heads,
                num_q_heads,
                t_mid,
                tc,
                scale,
                main_cu,
            )
        else:
            with torch.cuda.stream(aux_s):
                k2_mid(
                    zvw,
                    zvw,
                    ws_q_bar,
                    ws_erase_bar,
                    ws_key_tail,
                    ws_aqk,
                    ws_akk,
                    ws_gs_delta,
                    ws_gamma_end,
                    cu_mid,
                    so_mid,
                    cu_mid,
                    cu_mid,
                    eye_k,
                    dout,
                    m_mid,
                    n_mid,
                    num_q_heads,
                    num_q_heads,
                    t_mid,
                    tc,
                    scale,
                    aux_cu,
                )
            main_s.wait_stream(aux_s)

    # Tiny FP32 state-carry scan on main_stream
    carries = torch.empty((n_p1, num_v_heads, VALUE_SIZE, HEAD_SIZE), dtype=torch.float32, device=device)
    carries[0].copy_(states_p1[0])
    if n_mid > 0:
        m_exp = m_mid.repeat_interleave(gva, dim=1) if gva > 1 else m_mid
        for i in range(n_mid):
            torch.matmul(carries[i], m_exp[i], out=carries[i + 1])
            carries[i + 1].add_(states_p1[i + 1])

    # Pass 2: segments 1..P-1 using exact carries, reusing SAME K1 workspace!
    v_p2 = v[s_p2:]
    w_p2 = w[s_p2:]
    o_p2 = output[s_p2:]
    t_p2 = total_tokens - s_p2
    store_final = output_state is not None
    if store_final:
        # Only the final segment (index n_p1 - 1) writes to the caller's output_state!
        # Use final_state_indices with -1 for segments 1..P-2 to avoid allocating an
        # unnecessary (P-1)-slot state tensor AND directly honor paged output_state slots!
        if final_state_indices is not None:
            p2_final_idx = torch.full((n_p1,), -1, dtype=final_state_indices.dtype, device=device)
            p2_final_idx[-1:].copy_(final_state_indices[0:1])
        else:
            p2_final_idx = torch.full((n_p1,), -1, dtype=torch.int32, device=device)
            p2_final_idx[-1:].zero_()
        use_p2_final_idx = True
        p2_final_tensor = output_state
    else:
        p2_final_idx = cu_p2
        use_p2_final_idx = False
        p2_final_tensor = o_p2

    use_v64_p2 = n_p1 * num_v_heads * 2 <= sm_count
    k2_p2 = compile_k2_fn(
        v_p2,
        w_p2,
        ws,
        cu_p2,
        so_p2,
        cu_p2,
        p2_final_idx,
        carries,
        o_p2,
        p2_final_tensor,
        n_p1,
        num_q_heads,
        num_v_heads,
        t_p2,
        tc,
        scale,
        has_initial_state=True,
        store_final_state=store_final,
        use_v64=use_v64_p2,
        single_sequence=False,
        use_lpt32=False,
        use_init_idx=False,
        use_final_idx=use_p2_final_idx,
        strided_inputs=strided_inputs,
        stream=main_cu,
    )
    k2_p2(
        v_p2,
        w_p2,
        ws_q_bar,
        ws_erase_bar,
        ws_key_tail,
        ws_aqk,
        ws_akk,
        ws_gs_delta,
        ws_gamma_end,
        cu_p2,
        so_p2,
        cu_p2,
        p2_final_idx,
        carries,
        o_p2,
        p2_final_tensor,
        n_p1,
        num_q_heads,
        num_v_heads,
        t_p2,
        tc,
        scale,
        main_cu,
    )
