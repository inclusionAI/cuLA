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

"""Public standalone KDA APIs."""

__all__ = [
    "chunk_kda_fwd_intra",
    "kda_decode",
    "kda_decode_mtp",
    "kda_decode_mtp_recurrent",
    "kda_decode_mtp_recurrent_ws",
    "kda_conv_decode_mtp_verify",
    "kda_conv_decode_mtp_kvbuffer",
    "kda_flush_kvbuffer",
    "kda_flush_kvbuffer_all_layers",
    "kda_packed_decode",
    "fused_sigmoid_gating_delta_rule_update",
    "flashkda_prefill",
    "kda_prefill",
    "AllGatherKimiCPTransport",
    "KimiCPBoundaryTransport",
    "KimiCPPlan",
    "build_kimi_cp_plan",
    "cudnn_kda_cp",
]

_LAZY = {
    "chunk_kda": ("cula.kda.chunk", "chunk_kda"),
    "chunk_kda_fwd_intra": ("cula.kda.chunk_intra", "chunk_kda_fwd_intra"),
    "flashkda_prefill": ("cula.kda.flashkda", "cula_kda_prefill"),
    "kda_prefill": ("cula.kda.prefill", "kda_prefill"),
    "AllGatherKimiCPTransport": ("cula.distributed", "AllGatherKimiCPTransport"),
    "KimiCPBoundaryTransport": ("cula.distributed", "KimiCPBoundaryTransport"),
    "KimiCPPlan": ("cula.distributed", "KimiCPPlan"),
    "build_kimi_cp_plan": ("cula.distributed", "build_kimi_cp_plan"),
    "cudnn_kda_cp": ("cula.distributed", "cudnn_kda_cp"),
    "kda_decode": ("cula.ops.kda.decode.cute", "kda_decode"),
    "kda_decode_mtp": ("cula.ops.kda.decode.mtp", "kda_decode_mtp"),
    "kda_decode_mtp_recurrent": ("cula.ops.kda.decode.mtp", "kda_decode_mtp_recurrent"),
    "kda_decode_mtp_recurrent_ws": (
        "cula.ops.kda.decode.mtp",
        "kda_decode_mtp_recurrent_ws",
    ),
    "kda_conv_decode_mtp_verify": (
        "cula.ops.kda.decode.mtp_conv",
        "kda_conv_decode_mtp_verify",
    ),
    "kda_conv_decode_mtp_kvbuffer": (
        "cula.ops.kda.decode.mtp_conv_kvbuffer",
        "kda_conv_decode_mtp_kvbuffer",
    ),
    "kda_flush_kvbuffer": (
        "cula.ops.kda.decode.mtp_kvbuffer",
        "kda_flush_kvbuffer",
    ),
    "kda_flush_kvbuffer_all_layers": (
        "cula.ops.kda.decode.mtp_kvbuffer",
        "kda_flush_kvbuffer_all_layers",
    ),
    "kda_packed_decode": ("cula.ops.kda.decode.cute", "kda_packed_decode"),
    "fused_sigmoid_gating_delta_rule_update": (
        "cula.ops.kda.decode.cute",
        "fused_sigmoid_gating_delta_rule_update",
    ),
}


def __getattr__(name):
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(target[0]), target[1])


def __dir__():
    # Explicit imports can opt into training without making wildcard imports load Triton.
    return sorted(_LAZY)
