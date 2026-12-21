"""K1: register-resident, zero-SMEM warp-shuffle KDA single-token decode (SM80, vk).

One CTA per (sequence, value head, 128-row V tile), 256 threads = 8 warps.
Each warp owns 16 V rows; each lane owns 4 contiguous K elements of those rows
(64 fp32 state registers per lane). State rows are loaded/stored as one
8-byte (16-bit) or 16-byte (fp32) vector per lane per row; q/k/g/beta are
recomputed per warp and all K reductions are warp shuffles. No shared memory,
no CTA barriers.
"""

import torch
from cutlass.cute.runtime import from_dlpack
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

K1_K = 128
K1_VEC = 4
K1_ROWS_PER_WARP = 16
K1_NUM_WARPS = 8
K1_THREADS = 32 * K1_NUM_WARPS
K1_TILE_V = K1_ROWS_PER_WARP * K1_NUM_WARPS

_compiled_k1: dict[tuple, object] = {}
_jit_k1 = None


@cute.kernel
def kda_k1_kernel(
    q: cute.Tensor,  # (N, 1, H, K) bf16
    k: cute.Tensor,  # (N, 1, H, K) bf16
    v: cute.Tensor,  # (N, 1, HV, V) bf16
    a: cute.Tensor,  # (N, HV, K) bf16
    b: cute.Tensor,  # (N, HV) bf16
    A_log: cute.Tensor,  # (HV,) fp32
    dt_bias: cute.Tensor,  # (HV, K) fp32
    h0_source: cute.Tensor,  # (pool, HV, V, K) fp32/fp16/bf16
    h0_indices: cute.Tensor,  # (N,) int32
    o: cute.Tensor,  # (N, 1, HV, V) bf16
    softplus_beta: cutlass.Constexpr[float],
    softplus_threshold: cutlass.Constexpr[float],
    scale: cutlass.Constexpr[float],
    H: cutlass.Constexpr[int],
    HV: cutlass.Constexpr[int],
    K: cutlass.Constexpr[int],
    V: cutlass.Constexpr[int],
    use_qk_l2norm: cutlass.Constexpr[bool],
    state_is_fp32: cutlass.Constexpr[bool],
):
    num_v_tiles: cutlass.Constexpr[int] = V // K1_TILE_V

    tidx, _, _ = cute.arch.thread_idx()
    lane_id = tidx % 32
    warp_idx = cute.arch.warp_idx()
    warp_idx = cute.arch.make_warp_uniform(warp_idx)
    block_idx, _, _ = cute.arch.block_idx()

    i_v = block_idx % num_v_tiles
    tmp = block_idx // num_v_tiles
    i_hv = tmp % HV
    i_n = tmp // HV
    i_h = i_hv // (HV // H)

    pool_idx = h0_indices[i_n]
    if pool_idx >= 0 and pool_idx < h0_source.layout.shape[0]:
        r_q = cute.make_rmem_tensor(cute.make_layout((K1_VEC,), stride=(1,)), cutlass.Float32)
        r_k = cute.make_rmem_tensor(cute.make_layout((K1_VEC,), stride=(1,)), cutlass.Float32)
        r_g = cute.make_rmem_tensor(cute.make_layout((K1_VEC,), stride=(1,)), cutlass.Float32)
        r_gk = cute.make_rmem_tensor(cute.make_layout((K1_VEC,), stride=(1,)), cutlass.Float32)
        r_h = cute.make_rmem_tensor(
            cute.make_layout((K1_ROWS_PER_WARP, K1_VEC), stride=(K1_VEC, 1)), cutlass.Float32
        )
        r_qk_io = cute.make_rmem_tensor(cute.make_layout((K1_VEC,), stride=(1,)), cutlass.BFloat16)
        r_io = cute.make_rmem_tensor(
            cute.make_layout((K1_ROWS_PER_WARP // 2, K1_VEC), stride=(K1_VEC, 1)), h0_source.element_type
        )

        # q/k slice for this lane's 4 K elements (shared by all 16 rows).
        q_tile = cute.local_tile(q, (1, 1, 1, K1_VEC), (i_n, 0, i_h, lane_id))
        cute.autovec_copy(q_tile, r_qk_io)
        for j in cutlass.range_constexpr(K1_VEC):
            r_q[j] = cutlass.Float32(r_qk_io[j])
        k_tile = cute.local_tile(k, (1, 1, 1, K1_VEC), (i_n, 0, i_h, lane_id))
        cute.autovec_copy(k_tile, r_qk_io)
        for j in cutlass.range_constexpr(K1_VEC):
            r_k[j] = cutlass.Float32(r_qk_io[j])

        if cutlass.const_expr(use_qk_l2norm):
            sum_q = cutlass.Float32(0.0)
            sum_k = cutlass.Float32(0.0)
            for j in cutlass.range_constexpr(K1_VEC):
                sum_q += r_q[j] * r_q[j]
                sum_k += r_k[j] * r_k[j]
            for offset in [16, 8, 4, 2, 1]:
                sum_q += cute.arch.shuffle_sync_bfly(sum_q, offset=offset, mask=-1, mask_and_clamp=31)
                sum_k += cute.arch.shuffle_sync_bfly(sum_k, offset=offset, mask=-1, mask_and_clamp=31)
            inv_norm_q_scaled = cute.rsqrt(sum_q + 1e-6) * scale
            inv_norm_k = cute.rsqrt(sum_k + 1e-6)
            for j in cutlass.range_constexpr(K1_VEC):
                r_q[j] = r_q[j] * inv_norm_q_scaled
                r_k[j] = r_k[j] * inv_norm_k
        else:
            for j in cutlass.range_constexpr(K1_VEC):
                r_q[j] = r_q[j] * scale

        # Per-channel decay gate g = exp(-exp(A_log) * softplus(a + dt_bias)).
        r_exp_A = cute.exp(cutlass.Float32(A_log[i_hv]))
        a_tile = cute.local_tile(a, (1, 1, K1_VEC), (i_n, i_hv, lane_id))
        cute.autovec_copy(a_tile, r_qk_io)
        dt_tile = cute.local_tile(dt_bias, (1, K1_VEC), (i_hv, lane_id))
        cute.autovec_copy(dt_tile, r_g)
        for j in cutlass.range_constexpr(K1_VEC):
            x = cutlass.Float32(r_qk_io[j]) + r_g[j]
            beta_x = softplus_beta * x
            softplus_x = x
            if beta_x <= softplus_threshold:
                exp_beta_x = cute.exp(beta_x)
                log_input = cutlass.Float32(1.0 + exp_beta_x)
                log_result = cutlass.Float32(cute.log(log_input))
                softplus_x = cutlass.Float32((cutlass.Float32(1.0) / softplus_beta) * log_result)
            r_g[j] = cute.exp(-r_exp_A * softplus_x)
            r_gk[j] = r_g[j] * r_k[j]

        r_b = cutlass.Float32(b[i_n, i_hv])
        r_beta = cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.exp(-r_b))

        # Load all 16 state rows for this warp as contiguous 4-element vectors.
        v_base = i_v * K1_TILE_V + warp_idx * K1_ROWS_PER_WARP
        half_rows: cutlass.Constexpr[int] = K1_ROWS_PER_WARP // 2
        if cutlass.const_expr(state_is_fp32):
            for r in cutlass.range_constexpr(K1_ROWS_PER_WARP):
                h_tile = cute.local_tile(h0_source, (1, 1, 1, K1_VEC), (pool_idx, i_hv, v_base + r, lane_id))
                cute.autovec_copy(h_tile, cute.slice_(r_h, (r, None)))
        else:
            # 16-bit state: vector-load 8 rows into a 16-bit staging buffer, then
            # convert to fp32 registers (keeps the io buffer at 16 regs).
            for chunk in cutlass.range_constexpr(2):
                for rr in cutlass.range_constexpr(half_rows):
                    r = chunk * half_rows + rr
                    h_tile = cute.local_tile(h0_source, (1, 1, 1, K1_VEC), (pool_idx, i_hv, v_base + r, lane_id))
                    cute.autovec_copy(h_tile, cute.slice_(r_io, (rr, None)))
                for rr in cutlass.range_constexpr(half_rows):
                    for j in cutlass.range_constexpr(K1_VEC):
                        r_h[chunk * half_rows + rr, j] = cutlass.Float32(r_io[rr, j])

        # Delta-rule recurrence in registers, reduced over K with warp shuffles.
        for r in cutlass.range_constexpr(K1_ROWS_PER_WARP):
            dot_hk = cutlass.Float32(0.0)
            for j in cutlass.range_constexpr(K1_VEC):
                dot_hk += r_h[r, j] * r_gk[j]
            for offset in [16, 8, 4, 2, 1]:
                dot_hk += cute.arch.shuffle_sync_bfly(dot_hk, offset=offset, mask=-1, mask_and_clamp=31)
            r_v = cutlass.Float32(v[i_n, 0, i_hv, v_base + r])
            v_new = r_beta * (r_v - dot_hk)
            dot_hq = cutlass.Float32(0.0)
            for j in cutlass.range_constexpr(K1_VEC):
                r_h[r, j] = r_h[r, j] * r_g[j] + v_new * r_k[j]
                dot_hq += r_h[r, j] * r_q[j]
            for offset in [16, 8, 4, 2, 1]:
                dot_hq += cute.arch.shuffle_sync_bfly(dot_hq, offset=offset, mask=-1, mask_and_clamp=31)
            if lane_id == 0:
                o[i_n, 0, i_hv, v_base + r] = cutlass.BFloat16(dot_hq)

        # Round once and store state rows back.
        if cutlass.const_expr(state_is_fp32):
            for r in cutlass.range_constexpr(K1_ROWS_PER_WARP):
                h_tile_out = cute.local_tile(h0_source, (1, 1, 1, K1_VEC), (pool_idx, i_hv, v_base + r, lane_id))
                cute.autovec_copy(cute.slice_(r_h, (r, None)), h_tile_out)
        else:
            for chunk in cutlass.range_constexpr(2):
                for rr in cutlass.range_constexpr(half_rows):
                    r = chunk * half_rows + rr
                    for j in cutlass.range_constexpr(K1_VEC):
                        r_io[rr, j] = h0_source.element_type(r_h[r, j])
                for rr in cutlass.range_constexpr(half_rows):
                    r = chunk * half_rows + rr
                    h_tile_out = cute.local_tile(h0_source, (1, 1, 1, K1_VEC), (pool_idx, i_hv, v_base + r, lane_id))
                    cute.autovec_copy(cute.slice_(r_io, (rr, None)), h_tile_out)
    else:
        v_base = i_v * K1_TILE_V + warp_idx * K1_ROWS_PER_WARP
        if lane_id == 0:
            for r in cutlass.range_constexpr(K1_ROWS_PER_WARP):
                o[i_n, 0, i_hv, v_base + r] = cutlass.BFloat16(0.0)


def _get_k1_jit():
    global _jit_k1
    if _jit_k1 is None:

        @cute.jit
        def run_k1(
            q: cute.Tensor,
            k: cute.Tensor,
            v: cute.Tensor,
            a: cute.Tensor,
            b: cute.Tensor,
            A_log: cute.Tensor,
            dt_bias: cute.Tensor,
            h0_source: cute.Tensor,
            h0_indices: cute.Tensor,
            o: cute.Tensor,
            softplus_beta: cutlass.Constexpr[float],
            softplus_threshold: cutlass.Constexpr[float],
            scale: cutlass.Constexpr[float],
            H: cutlass.Constexpr[int],
            HV: cutlass.Constexpr[int],
            K: cutlass.Constexpr[int],
            V: cutlass.Constexpr[int],
            use_qk_l2norm: cutlass.Constexpr[bool],
            state_is_fp32: cutlass.Constexpr[bool],
            stream: cuda.CUstream,
        ):
            N = h0_indices.layout.shape[0]
            num_v_tiles = V // K1_TILE_V
            grid = N * HV * num_v_tiles
            kda_k1_kernel(
                q,
                k,
                v,
                a,
                b,
                A_log,
                dt_bias,
                h0_source,
                h0_indices,
                o,
                softplus_beta,
                softplus_threshold,
                scale,
                H,
                HV,
                K,
                V,
                use_qk_l2norm,
                state_is_fp32,
            ).launch(
                grid=(grid, 1, 1),
                block=[K1_THREADS, 1, 1],
                smem=0,
                stream=stream,
            )

        _jit_k1 = run_k1
    return _jit_k1


def _make_mock_tensor(shape, dtype, stride=None, device="cuda"):
    if stride is None:
        return torch.zeros(shape, dtype=dtype, device=device)
    out = torch.empty_strided(shape, stride, dtype=dtype, device=device)
    out.zero_()
    return out


def _get_compiled_k1(
    N,
    H,
    HV,
    K,
    V,
    pool_size,
    state_dtype,
    q_stride,
    k_stride,
    v_stride,
    scale,
    use_qk_l2norm,
    softplus_beta,
    softplus_threshold,
    state,
):
    key = (
        N,
        H,
        HV,
        K,
        V,
        pool_size,
        state_dtype,
        q_stride,
        k_stride,
        v_stride,
        scale,
        use_qk_l2norm,
        softplus_beta,
        softplus_threshold,
    )
    if key in _compiled_k1:
        return _compiled_k1[key]

    q = _make_mock_tensor((N, 1, H, K), torch.bfloat16, q_stride)
    k = _make_mock_tensor((N, 1, H, K), torch.bfloat16, k_stride)
    v = _make_mock_tensor((N, 1, HV, V), torch.bfloat16, v_stride)
    a = torch.zeros(N, HV, K, dtype=torch.bfloat16, device="cuda")
    b = torch.zeros(N, HV, dtype=torch.bfloat16, device="cuda")
    A_log = torch.zeros(HV, dtype=torch.float32, device="cuda")
    dt_bias = torch.zeros(HV, K, dtype=torch.float32, device="cuda")
    # Compile against the caller's live state pool: allocating a second full
    # pool here (e.g. 8 GiB for pool=1024, HV=128, V=K=128 FP32) can OOM.
    h0_source = state
    h0_indices = torch.zeros(N, dtype=torch.int32, device="cuda")
    o = torch.zeros(N, 1, HV, V, dtype=torch.bfloat16, device="cuda")

    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled = cute.compile(
        _get_k1_jit(),
        from_dlpack(q, assumed_align=16),
        from_dlpack(k, assumed_align=16),
        from_dlpack(v, assumed_align=16),
        from_dlpack(a, assumed_align=16),
        from_dlpack(b, assumed_align=16),
        from_dlpack(A_log, assumed_align=16),
        from_dlpack(dt_bias, assumed_align=16),
        from_dlpack(h0_source, assumed_align=16),
        from_dlpack(h0_indices, assumed_align=16),
        from_dlpack(o, assumed_align=16),
        softplus_beta=softplus_beta,
        softplus_threshold=softplus_threshold,
        scale=scale,
        H=H,
        HV=HV,
        K=K,
        V=V,
        use_qk_l2norm=use_qk_l2norm,
        state_is_fp32=state_dtype == torch.float32,
        stream=stream,
        options="--enable-tvm-ffi --opt-level 1",
    )
    _compiled_k1[key] = compiled
    return compiled


def kda_decode_k1(
    q,
    k,
    v,
    a,
    b,
    A_log,
    dt_bias,
    state,
    indices,
    o,
    *,
    scale,
    use_qk_l2norm,
    softplus_beta,
    softplus_threshold,
):
    """Launch K1 for already-normalized vk decode inputs.

    Canonical shapes: q/k ``(N,1,H,K)`` (may be strided rows), a ``(N,HV,K)``,
    b ``(N,HV)``, v/o ``(N,1,HV,V)``, state ``(pool,HV,V,K)``.
    Returns False when the inputs are outside K1's contract (caller falls back).
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or o.ndim != 4:
        return False
    if state.ndim != 4 or a.ndim != 3 or b.ndim != 2:
        return False
    N, _, H, K = q.shape
    HV = state.shape[1]
    V = state.shape[2]
    pool_size = state.shape[0]
    if (
        K != K1_K
        or state.shape[3] != K1_K
        or V % K1_TILE_V != 0
        or H <= 0
        or HV % H != 0
        or indices.shape != (N,)
        or q.shape != (N, 1, H, K)
        or k.shape != (N, 1, H, K)
        or v.shape != (N, 1, HV, V)
        or o.shape != (N, 1, HV, V)
        or a.shape != (N, HV, K)
        or b.shape != (N, HV)
        or A_log.numel() != HV
        or tuple(dt_bias.shape) != (HV, K)
    ):
        return False
    if (
        q.dtype != torch.bfloat16
        or k.dtype != torch.bfloat16
        or v.dtype != torch.bfloat16
        or a.dtype != torch.bfloat16
        or b.dtype != torch.bfloat16
        or o.dtype != torch.bfloat16
        or A_log.dtype != torch.float32
        or dt_bias.dtype != torch.float32
        or state.dtype not in (torch.float32, torch.float16, torch.bfloat16)
        or indices.dtype != torch.int32
        or q.device.type != "cuda"
    ):
        return False
    if not (
        a.is_contiguous()
        and b.is_contiguous()
        and o.is_contiguous()
        and A_log.is_contiguous()
        and dt_bias.is_contiguous()
        and state.is_contiguous()
        and indices.is_contiguous()
    ):
        return False
    if q.device != state.device or indices.device != q.device:
        return False
    major, _ = torch.cuda.get_device_capability(q.device)
    if major != 8:
        return False

    compiled = _get_compiled_k1(
        N,
        H,
        HV,
        K,
        V,
        pool_size,
        state.dtype,
        tuple(q.stride()),
        tuple(k.stride()),
        tuple(v.stride()),
        scale,
        bool(use_qk_l2norm),
        softplus_beta,
        softplus_threshold,
        state,
    )
    compiled(
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        state,
        indices,
        o,
        cuda.CUstream(int(torch.cuda.current_stream(q.device).cuda_stream)),
    )
    return True
