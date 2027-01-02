# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Static inventory for the supported standalone kernel surface."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

KernelFamily = Literal["kda", "lightning", "gdn"]
KernelLevel = Literal["operator", "composite", "primitive"]
KernelStatus = Literal["stable", "specialized", "experimental"]


@dataclass(frozen=True, slots=True)
class KernelSpec:
    name: str
    family: KernelFamily
    level: KernelLevel
    architectures: tuple[str, ...]
    status: KernelStatus
    summary: str


_KERNELS = (
    KernelSpec(
        "kda_prefill", "kda", "operator", ("sm80", "sm90", "sm100", "sm103"), "stable", "Forward-only FlashKDA prefill."
    ),
    KernelSpec("kda_decode", "kda", "operator", ("sm80", "sm90+"), "stable", "Single-token and packed recurrent decode."),
    KernelSpec("kda_packed_decode", "kda", "operator", ("sm80", "sm90+"), "stable", "Packed recurrent decode."),
    KernelSpec("kda_decode_mtp", "kda", "operator", ("sm80", "sm90+"), "specialized", "Multi-token prediction verify/decode."),
    KernelSpec(
        "kda_decode_mtp_recurrent",
        "kda",
        "operator",
        ("sm80", "sm90+"),
        "specialized",
        "Recurrent multi-token prediction decode.",
    ),
    KernelSpec(
        "kda_decode_mtp_recurrent_ws",
        "kda",
        "operator",
        ("sm80", "sm90+"),
        "specialized",
        "Workspace-managed recurrent multi-token prediction decode.",
    ),
    KernelSpec(
        "kda_conv_decode_mtp_verify",
        "kda",
        "operator",
        ("sm80", "sm90+"),
        "specialized",
        "Fused short-convolution and KDA MTP verification.",
    ),
    KernelSpec(
        "kda_conv_decode_mtp_kvbuffer",
        "kda",
        "operator",
        ("sm80", "sm90+"),
        "specialized",
        "Fused short-convolution, KDA MTP, and KV-buffer update.",
    ),
    KernelSpec(
        "kda_flush_kvbuffer",
        "kda",
        "operator",
        ("sm80", "sm90+"),
        "specialized",
        "Flush accepted speculative tokens into one KDA KV buffer.",
    ),
    KernelSpec(
        "kda_flush_kvbuffer_all_layers",
        "kda",
        "operator",
        ("sm80", "sm90+"),
        "specialized",
        "Flush accepted speculative tokens across KDA layer buffers.",
    ),
    KernelSpec(
        "chunk_kda_fwd_intra",
        "kda",
        "composite",
        ("sm100", "sm103"),
        "specialized",
        "Chunk intra matrices plus W/U preparation from preprocessed gates.",
    ),
    KernelSpec(
        "chunk_kda_fwd_intra_sm100_from_gk",
        "kda",
        "primitive",
        ("sm100", "sm103"),
        "specialized",
        "Bitwise-oriented Aqk/Akk construction from cumulative FP32 gates.",
    ),
    KernelSpec(
        "chunk_kda_fwd_full_sm100_from_gk",
        "kda",
        "composite",
        ("sm100", "sm103"),
        "specialized",
        "Optimized fixed-length KDA intra and W/U composition.",
    ),
    KernelSpec(
        "recompute_w_u_fwd",
        "kda",
        "primitive",
        ("sm100", "sm103"),
        "specialized",
        "W/U/KG preparation for modular chunk KDA.",
    ),
    KernelSpec(
        "recompute_w_u_from_preprocessed",
        "kda",
        "primitive",
        ("sm100", "sm103"),
        "specialized",
        "W/U recomputation from preprocessed KDA intermediates.",
    ),
    KernelSpec(
        "chunk_gated_delta_rule_fwd_h",
        "kda",
        "primitive",
        ("sm100", "sm103"),
        "specialized",
        "Inter-chunk recurrent-state propagation.",
    ),
    KernelSpec(
        "chunk_gla_fwd_o",
        "kda",
        "primitive",
        ("sm100", "sm103"),
        "specialized",
        "Chunk output projection from recurrent state and intra attention.",
    ),
    KernelSpec(
        "kda_bwd_wy_dqkg_sm100",
        "kda",
        "primitive",
        ("sm100", "sm103"),
        "experimental",
        "Fused W/Y-related KDA backward gradients.",
    ),
    KernelSpec(
        "kda_bwd_wy_dqkg_sm80",
        "kda",
        "primitive",
        ("sm80",),
        "experimental",
        "Ampere fused W/Y-related KDA backward gradients.",
    ),
    KernelSpec(
        "kda_bwd_wy_dqkg_sm90",
        "kda",
        "primitive",
        ("sm90",),
        "experimental",
        "Hopper fused W/Y-related KDA backward gradients.",
    ),
    KernelSpec(
        "lightning_attn_fwd",
        "lightning",
        "operator",
        ("sm80", "sm90", "sm100", "sm103"),
        "stable",
        "Fixed-length Lightning Attention prefill.",
    ),
    KernelSpec(
        "lightning_attn_fwd_varlen",
        "lightning",
        "operator",
        ("sm80", "sm90", "sm100", "sm103"),
        "stable",
        "Packed variable-length Lightning Attention prefill.",
    ),
    KernelSpec(
        "linear_attention_decode",
        "lightning",
        "operator",
        ("sm80", "sm90+"),
        "stable",
        "Recurrent Lightning Attention decode.",
    ),
    KernelSpec(
        "linear_attention_decode_mtp",
        "lightning",
        "operator",
        ("sm80", "sm90+"),
        "specialized",
        "Multi-token Lightning Attention verification.",
    ),
    KernelSpec(
        "linear_attention_verify_kvbuffer",
        "lightning",
        "operator",
        ("sm80", "sm90+"),
        "specialized",
        "MTP verification against a pooled state/KV buffer.",
    ),
    KernelSpec(
        "linear_attention_state_update_kvbuffer",
        "lightning",
        "operator",
        ("sm80", "sm90+"),
        "specialized",
        "Update a Lightning Attention state/KV buffer.",
    ),
    KernelSpec(
        "linear_attention_state_update_kvbuffer_fused",
        "lightning",
        "operator",
        ("sm80", "sm90+"),
        "specialized",
        "Fused Lightning Attention state/KV-buffer update.",
    ),
    KernelSpec(
        "gdn_decode",
        "gdn",
        "operator",
        ("sm90",),
        "stable",
        "Hopper SM90 single-token Gated DeltaNet (GDN) recurrent decode with native GVA support.",
    ),
    KernelSpec(
        "gdn_packed_decode",
        "gdn",
        "operator",
        ("sm90",),
        "stable",
        "Hopper SM90 packed single-token GDN decode.",
    ),
    KernelSpec(
        "gdn_decode_mtp",
        "gdn",
        "operator",
        ("sm90",),
        "specialized",
        "Hopper SM90 GDN multi-token prediction (MTP) verify/decode.",
    ),
    KernelSpec(
        "gdn_decode_mtp_recurrent",
        "gdn",
        "operator",
        ("sm90",),
        "specialized",
        "Hopper SM90 recurrent GDN MTP decode.",
    ),
    KernelSpec(
        "gdn_decode_mtp_recurrent_ws",
        "gdn",
        "operator",
        ("sm90",),
        "specialized",
        "Hopper SM90 workspace-managed recurrent GDN MTP decode.",
    ),
    KernelSpec(
        "gdn_varlen_decode_mtp",
        "gdn",
        "operator",
        ("sm90",),
        "specialized",
        "Hopper SM90 continuous-batching variable-length GDN decode/MTP.",
    ),
    KernelSpec(
        "gdn_conv_decode_mtp_verify",
        "gdn",
        "operator",
        ("sm90",),
        "specialized",
        "Hopper SM90 fused Short-Conv1d(W=4) + SiLU + L2Norm + GDN MTP verification.",
    ),
    KernelSpec(
        "gdn_conv_decode_mtp_gated_norm",
        "gdn",
        "operator",
        ("sm90",),
        "specialized",
        "Hopper SM90 fused Short-Conv1d(W=4) + GDN MTP + gated RMSNorm.",
    ),
    KernelSpec(
        "gdn_conv_decode_mtp_kvbuffer",
        "gdn",
        "operator",
        ("sm90",),
        "specialized",
        "Hopper SM90 fused Short-Conv1d(W=4) + GDN MTP verification with speculative KV-buffer.",
    ),
    KernelSpec(
        "gdn_flush_kvbuffer",
        "gdn",
        "operator",
        ("sm90",),
        "specialized",
        "Flush accepted speculative tokens into one GDN state pool.",
    ),
    KernelSpec(
        "gdn_flush_kvbuffer_and_conv",
        "gdn",
        "operator",
        ("sm90",),
        "specialized",
        "Fused speculative commit flushing GDN KV-buffer state and conv_state rollback.",
    ),
    KernelSpec(
        "gdn_flush_kvbuffer_all_layers",
        "gdn",
        "operator",
        ("sm90",),
        "specialized",
        "Single-launch multi-layer flush of accepted speculative tokens across GDN state pools.",
    ),
)

_BY_NAME = {spec.name: spec for spec in _KERNELS}


def list_kernels(*, family: KernelFamily | None = None, level: KernelLevel | None = None) -> tuple[KernelSpec, ...]:
    """Return immutable kernel metadata, optionally filtered by family/level."""

    return tuple(
        spec for spec in _KERNELS if (family is None or spec.family == family) and (level is None or spec.level == level)
    )


def get_kernel(name: str) -> KernelSpec:
    """Return one kernel specification by public name."""

    try:
        return _BY_NAME[name]
    except KeyError as error:
        raise KeyError(f"unknown standalone kernel {name!r}") from error


__all__ = ["KernelSpec", "get_kernel", "list_kernels"]
