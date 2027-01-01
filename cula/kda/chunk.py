# Copyright 2025-2026 Ant Group Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# Related files are modified and supported by the Moonshot AI Team

"""SM90/SM100 modular chunk KDA public API and autograd wrapper."""

import warnings
from typing import Literal

import torch

from cula._vendor.fla.modules.l2norm import l2norm_bwd, l2norm_fwd
from cula._vendor.fla.ops.cp import FLACPContext
from cula._vendor.fla.ops.utils.index import prepare_chunk_indices
from cula._vendor.fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard
from cula.kda._beta import beta_sigmoid_bwd, beta_sigmoid_fwd
from cula.kda.chunk_bwd import chunk_kda_bwd
from cula.kda.chunk_fwd import chunk_kda_fwd
from cula.ops.kda.cp_mode import CPMode
from cula.ops.kda.index import validated_cu_seqlens_cpu
from cula.utils import get_device_sm_version


class ChunkKDAFunction(torch.autograd.Function):
    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        scale: float,
        initial_state: torch.Tensor,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        use_gate_in_kernel: bool = False,
        use_beta_sigmoid_in_kernel: bool = False,
        allow_neg_eigval: bool = False,
        cu_seqlens: torch.IntTensor | None = None,
        cu_seqlens_cpu: torch.IntTensor | None = None,
        safe_gate: bool = False,
        lower_bound: float | None = None,
        disable_recompute: bool = False,
        return_intermediate_states: bool = False,
        cp_context: FLACPContext | None = None,
        use_intracard_cp: CPMode | None = None,
    ):
        chunk_size = 64

        chunk_indices = (
            prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu) if cu_seqlens is not None else None
        )
        num_chunks = len(chunk_indices) if chunk_indices is not None else (q.shape[1] + chunk_size - 1) // chunk_size
        if num_chunks > 65535:
            raise ValueError("KDA supports at most 65535 chunks per launch")

        # Apply l2norm
        q_rstd, k_rstd = None, None
        if use_qk_l2norm_in_kernel:
            q, q_rstd = l2norm_fwd(q)
            k, k_rstd = l2norm_fwd(k)

        beta_raw = beta
        if use_beta_sigmoid_in_kernel:
            beta = beta_sigmoid_fwd(beta_raw, scale=2.0 if allow_neg_eigval else 1.0)

        g_org = g if use_gate_in_kernel else None

        (o, final_state, g, Aqk, Akk, w, u, qg, kg, v_new, h, initial_state) = chunk_kda_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
            chunk_indices=chunk_indices,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            use_gate_in_kernel=use_gate_in_kernel,
            A_log=A_log,
            dt_bias=dt_bias,
            disable_recompute=disable_recompute,
            return_intermediate_states=return_intermediate_states,
            cp_context=cp_context,
            use_intracard_cp=use_intracard_cp,
        )

        if return_intermediate_states:
            assert torch.is_inference_mode_enabled(), "return_intermediate_states is only allowed in inference mode"
            assert disable_recompute is False, "return_intermediate_states must be used with disable_recompute=False"
            return o.type_as(q), final_state, h

        ctx.save_for_backward(
            q,
            q_rstd,
            k,
            k_rstd,
            v,
            g,
            g_org,
            beta_raw,
            beta,
            A_log,
            dt_bias,
            Aqk,
            Akk,
            w,
            u,
            qg,
            kg,
            v_new,
            h,
            initial_state,
            cu_seqlens,
            chunk_indices,
        )
        ctx.chunk_size = chunk_size
        ctx.safe_gate = safe_gate
        ctx.scale = scale
        ctx.lower_bound = lower_bound
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        ctx.use_gate_in_kernel = use_gate_in_kernel
        ctx.use_beta_sigmoid_in_kernel = use_beta_sigmoid_in_kernel
        ctx.allow_neg_eigval = allow_neg_eigval
        ctx.disable_recompute = disable_recompute
        ctx.cp_context = cp_context
        return o.type_as(q), final_state

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(
        ctx,
        do: torch.Tensor,
        dht: torch.Tensor,
    ):
        (
            q,
            q_rstd,
            k,
            k_rstd,
            v,
            g,
            g_org,
            beta_raw,
            beta,
            A_log,
            dt_bias,
            Aqk,
            Akk,
            w,
            u,
            qg,
            kg,
            v_new,
            h,
            initial_state,
            cu_seqlens,
            chunk_indices,
        ) = ctx.saved_tensors

        dq, dk, dv, db, dg, dh0, dA, dbias = chunk_kda_bwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            Aqk=Aqk,
            Akk=Akk,
            scale=ctx.scale,
            initial_state=initial_state,
            do=do,
            dht=dht,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=ctx.chunk_size,
            safe_gate=ctx.safe_gate,
            g_org=g_org,
            lower_bound=ctx.lower_bound,
            use_gate_in_kernel=ctx.use_gate_in_kernel,
            A_log=A_log,
            dt_bias=dt_bias,
            disable_recompute=ctx.disable_recompute,
            w=w,
            u=u,
            qg=qg,
            kg=kg,
            v_new=v_new,
            h=h,
            cp_context=ctx.cp_context,
        )
        if ctx.use_qk_l2norm_in_kernel:
            dq = l2norm_bwd(q, q_rstd, dq)
            dk = l2norm_bwd(k, k_rstd, dk)
        if ctx.use_beta_sigmoid_in_kernel:
            db = beta_sigmoid_bwd(beta_raw, db, scale=2.0 if ctx.allow_neg_eigval else 1.0)

        return (
            dq.to(q),
            dk.to(k),
            dv.to(v),
            dg.to(g),
            db.to(beta_raw),
            dA,
            dbias,
            None,
            dh0,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def _total_chunks(B: int, T: int, cu_seqlens_cpu: torch.Tensor | None) -> int:
    """Total chunk count for chunk_size=64 from shapes and the validated CPU offset mirror."""
    if cu_seqlens_cpu is None:
        return B * ((T + 63) // 64)
    lengths = cu_seqlens_cpu[1:] - cu_seqlens_cpu[:-1]
    return int(((lengths + 63) // 64).sum().item())


@torch.compiler.disable
def chunk_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    cu_seqlens: torch.IntTensor | None = None,
    cu_seqlens_cpu: torch.IntTensor | None = None,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    disable_recompute: bool = False,
    return_intermediate_states: bool = False,
    cp_context: FLACPContext = None,
    use_intracard_cp: Literal["auto"] | bool | None = None,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    state_v_first: bool = False,
    **kwargs,
):
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `[B, T, H, K]`.
        k (torch.Tensor):
            keys of shape `[B, T, H, K]`.
        v (torch.Tensor):
            values of shape `[B, T, HV, V]`. HV must be a positive multiple of H.
        g (torch.Tensor):
            (forget) gating tensor (in log space!) of shape `[B, T, HV, K]`.
        beta (torch.Tensor):
            betas of shape `[B, T, HV]`.
        scale (Optional[float]):
            Scale factor for the KDA attention scores.
            If not provided, it will default to `1 / sqrt(K)`. Default: `None`.
        initial_state (Optional[torch.Tensor]):
            Initial state of shape `[N, HV, K, V]` for `N` input sequences.
            For equal-length input sequences, `N` equals the batch size `B`.
            Default: `None`.
        output_final_state (Optional[bool]):
            Whether to output the final state of shape `[N, HV, K, V]`. Default: `False`.
        use_qk_l2norm_in_kernel (bool):
            Whether to apply L2norm to the q,k tensor internally. Default: `False`.
        use_gate_in_kernel (bool):
            Whether to compute the log-space KDA decay internally.
            - If `True`:
              Supply one `A_log` per value head and an optional flat `dt_bias` of shape `[HV * K]`.
              With `safe_gate=True`, the log decay is
              `lower_bound * sigmoid(exp(A_log).view(HV, 1) * (g + dt_bias.view(HV, K)))`.
              When the bias is omitted, the kernel uses zero.
            - If `False`, `g` is expected to be the pre-computed decay value.
            Default: `False`.
        use_beta_sigmoid_in_kernel (bool):
            Whether ``beta`` contains raw logits that should be transformed with
            ``sigmoid`` before the KDA kernel. Default: `False`.
        allow_neg_eigval (bool):
            When beta sigmoid is enabled, use ``2 * sigmoid(beta)`` so beta is
            in ``[0, 2)``. Default: `False`.
        state_v_first (bool):
            Expose recurrent states in ``[..., V, K]`` layout instead of the
            default ``[..., K, V]`` layout. Default: `False`.
        cu_seqlens (torch.IntTensor):
            Nondecreasing int32 offsets of shape `[N+1]` starting at zero and
            ending at the local token count `T`.
        cu_seqlens_cpu (torch.Tensor):
            Optional identical CPU mirror of the offsets (int32 or int64).
            Supply this to avoid copying offsets to the CPU for validation.
        safe_gate (bool):
            Whether the kernel can assume the input gate values `g` are in a safe range.
            Training requires `True` and a safe log decay range of approximately [-5, 0).
        lower_bound (Optional[float]):
            Lower bound for the forget gate activation function when `use_gate_in_kernel=True`.
            This parameter modifies the internal forget gate activation and is recommended
            to be set to `-5` when `safe_gate` is enabled. Default: `None`.
        disable_recompute (bool):
            Whether to disable gradient recomputation in the kernel. When `True`, the kernel
            will save all intermediate activations for backward pass, which is beneficial
            for training small models at the cost of increased memory usage. Default: `False`.
        cp_context (FLACPContext):
            Optional distributed context built with `cula.kda.cp.build_cp_context`.
        use_intracard_cp (bool or "auto"):
            Control single-device sequence splitting. Cannot be forced with `cp_context`.
        return_intermediate_states (bool):
            If True, returns intermediate state `h` for inference scenarios (e.g., vLLM).
            Must be used within `torch.inference_mode()` and will return a 3-tuple instead of 2-tuple.
            This is not intended for training as it bypasses autograd. Default: `False`.

    Returns:
        - Normal mode (return_intermediate_states=False): A tuple (o, final_state)
            o (torch.Tensor):
                Outputs of shape `[B, T, HV, V]`.
            final_state (torch.Tensor):
                Final state of shape `[N, HV, K, V]` if `output_final_state=True` else `None`.
        - Inference mode (return_intermediate_states=True): A tuple (o, final_state, h)
            o (torch.Tensor):
                Outputs of shape `[B, T, HV, V]`.
            final_state (torch.Tensor):
                Final state of shape `[N, HV, K, V]` if `output_final_state=True` else `None`.
            h (torch.Tensor):
                Intermediate states of shape `[B, NT, HV, K, V]` and dtype `bfloat16` for caching or further processing.
                - For equal-length sequences: `NT = #chunks_per_sequence` (typically `ceil(T / chunk_size)`)
                - For variable-length sequences (cu_seqlens): B is always 1 (flattened), NT is the total number of chunks across all sequences, determined by `prepare_chunk_indices(cu_seqlens, chunk_size)`

    Example::
        >>> import torch
        >>> from cula.kda import chunk_kda
        >>> q = torch.randn(1, 128, 2, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        >>> k, v = torch.randn_like(q), torch.randn_like(q)
        >>> g = -0.01 * torch.rand(q.shape, device="cuda")
        >>> beta = torch.rand(q.shape[:-1], device="cuda")
        >>> out, _ = chunk_kda(q, k, v, g, beta, safe_gate=True, use_qk_l2norm_in_kernel=True)
        >>> out.float().mean().backward()
    """

    use_intracard_cp = CPMode.parse(use_intracard_cp)

    if q.is_cuda and get_device_sm_version(q.device)[0] == 8:
        if cp_context is not None:
            raise NotImplementedError("SM80 chunk KDA training does not support FLA context parallelism (cp_context).")
        if use_intracard_cp is CPMode.FORCE:
            raise NotImplementedError("SM80 chunk KDA training does not support intracard CP.")

    if "transpose_state_layout" in kwargs:
        if state_v_first:
            raise ValueError("Cannot pass both `state_v_first` and the deprecated `transpose_state_layout`.")
        warnings.warn(
            "`transpose_state_layout` is deprecated and renamed to `state_v_first`.",
            DeprecationWarning,
            stacklevel=2,
        )
        state_v_first = kwargs.pop("transpose_state_layout")

    for name, value in (
        ("use_beta_sigmoid_in_kernel", use_beta_sigmoid_in_kernel),
        ("allow_neg_eigval", allow_neg_eigval),
        ("state_v_first", state_v_first),
    ):
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be boolean")
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError("`allow_neg_eigval=True` requires `use_beta_sigmoid_in_kernel=True`.")

    if cp_context is not None:
        if use_intracard_cp is CPMode.FORCE:
            raise ValueError("use_intracard_cp=True cannot be combined with FLA cp_context.")
        use_intracard_cp = CPMode.OFF
        assert initial_state is None, "Initial state is not supported for CP"
        assert output_final_state is False, "Output final state is not supported for CP"
        assert cp_context.cu_seqlens is not None, "cu_seqlens is required for CP"
        # Override cu_seqlens and cu_seqlens_cpu with the ones from the context
        cu_seqlens = cp_context.cu_seqlens
        cu_seqlens_cpu = cp_context.cu_seqlens_cpu

    if return_intermediate_states:
        if use_intracard_cp is CPMode.FORCE:
            raise ValueError("use_intracard_cp=True is not supported with return_intermediate_states=True.")
        use_intracard_cp = CPMode.OFF

    if q.ndim != 4 or q.shape != k.shape:
        raise ValueError(f"Expected matching 4D q and k, got {q.shape} and {k.shape}")
    if cu_seqlens is not None:
        cu_seqlens_cpu = validated_cu_seqlens_cpu(cu_seqlens, cu_seqlens_cpu)
        if cu_seqlens_cpu[-1].item() != q.shape[1]:
            raise ValueError(f"cu_seqlens must end at the local token count ({q.shape[1]})")
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`."
                f"Please flatten variable-length inputs before processing.",
            )
        if cu_seqlens.dtype != torch.int32:
            raise TypeError("cu_seqlens must be int32")

    A_log, dt_bias = kwargs.pop("A_log", None), kwargs.pop("dt_bias", None)
    chunk_size = kwargs.pop("chunk_size", 64)
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise TypeError("chunk_size must be an integer")
    if chunk_size != 64:
        raise ValueError("cuLA KDA training kernels require chunk_size=64; use FLA directly for chunk_size=32")
    if kwargs:
        raise TypeError(f"chunk_kda() got unexpected keyword arguments: {sorted(kwargs)}")
    if safe_gate and use_gate_in_kernel:
        if lower_bound is None:
            raise ValueError("`lower_bound` must be specified when `safe_gate=True` and `use_gate_in_kernel=True`.")
        if not (-5 <= lower_bound < 0):
            raise ValueError(f"`lower_bound` must be in the safe range [-5, 0), got {lower_bound}.")

    if v.ndim != 4 or v.shape[:2] != q.shape[:2]:
        raise ValueError(f"Expected 4D v with the same batch and token dimensions as q, got {v.shape} and {q.shape}")
    B, T, H, K = q.shape
    HV, V = v.shape[2:]
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        raise TypeError("q, k, v must be bfloat16")
    if beta.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError("beta must be bfloat16 or float32")
    if K != 128 or V != 128:
        raise ValueError("KDA requires key and value head dimensions of 128")
    if H <= 0 or HV <= 0 or HV % H:
        raise ValueError(f"Value heads ({HV}) must be a positive multiple of Q/K heads ({H})")
    # The CuTeDSL backends still use signed 32-bit element offsets. Triton
    # gate and cumsum launches map batch and value heads to grid.z.
    if v.numel() >= 2**31:
        raise ValueError("KDA requires fewer than 2**31 value elements per device")
    total_chunks = _total_chunks(B, T, cu_seqlens_cpu if cu_seqlens is not None else None)
    state_elements = total_chunks * HV * K * V
    if state_elements >= 2**31:
        raise ValueError(
            f"KDA requires fewer than 2**31 intermediate h/dH state elements per device, "
            f"got {state_elements} ({total_chunks} chunks * {HV} heads * {K} * {V})"
        )
    if B * HV > 65535:
        raise ValueError("KDA requires batch size times value heads <= 65535")
    if g.shape != (B, T, HV, K) or beta.shape != (B, T, HV):
        raise ValueError(f"Expected g shape {(B, T, HV, K)} and beta shape {(B, T, HV)}, got {g.shape} and {beta.shape}")
    if use_gate_in_kernel:
        if A_log is None or A_log.numel() != HV:
            raise ValueError(f"A_log must contain one element per value head ({HV})")
        if dt_bias is not None and dt_bias.shape != (HV * K,):
            raise ValueError(f"Expected dt_bias shape {(HV * K,)}, got {dt_bias.shape}")
    if initial_state is not None:
        num_sequences = B if cu_seqlens is None else len(cu_seqlens) - 1
        expected = (num_sequences, HV, V, K) if state_v_first else (num_sequences, HV, K, V)
        if initial_state.shape != expected:
            raise ValueError(f"Expected initial_state shape {expected}, got {initial_state.shape}")
        if initial_state.dtype != torch.float32:
            raise TypeError("initial_state must be float32")

    if scale is None:
        scale = k.shape[-1] ** -0.5
    internal_initial_state = initial_state
    if state_v_first and internal_initial_state is not None:
        internal_initial_state = internal_initial_state.transpose(-2, -1).contiguous()

    result = ChunkKDAFunction.apply(
        q,
        k,
        v,
        g,
        beta,
        A_log,
        dt_bias,
        scale,
        internal_initial_state,
        output_final_state,
        use_qk_l2norm_in_kernel,
        use_gate_in_kernel,
        use_beta_sigmoid_in_kernel,
        allow_neg_eigval,
        cu_seqlens,
        cu_seqlens_cpu,
        safe_gate,
        lower_bound,
        disable_recompute,
        return_intermediate_states,
        cp_context,
        use_intracard_cp,
    )
    if not state_v_first:
        return result

    if return_intermediate_states:
        o, final_state, h = result
        final_state = final_state.transpose(-2, -1).contiguous() if final_state is not None else None
        return o, final_state, h.transpose(-2, -1).contiguous()

    o, final_state = result
    final_state = final_state.transpose(-2, -1).contiguous() if final_state is not None else None
    return o, final_state
