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

__all__ = [
    "chunk_kda_bwd_wy_dqkg_fused",
    "kda_decode",
    "kda_decode_mtp",
    "kda_decode_mtp_recurrent",
    "kda_decode_mtp_recurrent_ws",
    "kda_conv_decode_mtp_verify",
    "kda_conv_decode_mtp_kvbuffer",
    "kda_flush_kvbuffer",
    "kda_flush_kvbuffer_all_layers",
    "fused_sigmoid_gating_delta_rule_update",
    "linear_attention_decode",
    "gdn_decode",
    "gdn_packed_decode",
    "gdn_decode_mtp",
    "gdn_decode_mtp_recurrent",
    "gdn_decode_mtp_recurrent_ws",
    "gdn_varlen_decode_mtp",
    "gdn_conv_decode_mtp_verify",
    "gdn_conv_decode_mtp_gated_norm",
    "gdn_conv_decode_mtp_kvbuffer",
    "gdn_flush_kvbuffer",
    "gdn_flush_kvbuffer_and_conv",
    "gdn_flush_kvbuffer_all_layers",
]

_LAZY = {
    "chunk_kda_bwd_wy_dqkg_fused": (
        "cula.ops.kda.sm90.bwd_wy_dqkg",
        "chunk_kda_bwd_wy_dqkg_fused",
    ),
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
    "fused_sigmoid_gating_delta_rule_update": (
        "cula.ops.kda.decode.cute",
        "fused_sigmoid_gating_delta_rule_update",
    ),
    "linear_attention_decode": ("cula.ops.lightning.decode", "linear_attention_decode"),
    "gdn_decode": ("cula.ops.gdn.decode.recurrent", "gdn_decode"),
    "gdn_packed_decode": ("cula.ops.gdn.decode.recurrent", "gdn_packed_decode"),
    "gdn_decode_mtp": ("cula.ops.gdn.decode.recurrent", "gdn_decode_mtp"),
    "gdn_decode_mtp_recurrent": ("cula.ops.gdn.decode.recurrent", "gdn_decode_mtp_recurrent"),
    "gdn_decode_mtp_recurrent_ws": ("cula.ops.gdn.decode.recurrent", "gdn_decode_mtp_recurrent_ws"),
    "gdn_varlen_decode_mtp": ("cula.ops.gdn.decode.serving", "gdn_varlen_decode_mtp"),
    "gdn_conv_decode_mtp_verify": ("cula.ops.gdn.decode.mtp_conv", "gdn_conv_decode_mtp_verify"),
    "gdn_conv_decode_mtp_gated_norm": ("cula.ops.gdn.decode.serving", "gdn_conv_decode_mtp_gated_norm"),
    "gdn_conv_decode_mtp_kvbuffer": ("cula.ops.gdn.decode.mtp_kvbuffer", "gdn_conv_decode_mtp_kvbuffer"),
    "gdn_flush_kvbuffer": ("cula.ops.gdn.decode.mtp_kvbuffer", "gdn_flush_kvbuffer"),
    "gdn_flush_kvbuffer_and_conv": ("cula.ops.gdn.decode.serving", "gdn_flush_kvbuffer_and_conv"),
    "gdn_flush_kvbuffer_all_layers": ("cula.ops.gdn.decode.mtp_kvbuffer", "gdn_flush_kvbuffer_all_layers"),
}


def __getattr__(name):
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(target[0]), target[1])


def __dir__():
    return sorted(__all__)
