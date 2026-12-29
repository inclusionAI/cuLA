# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Standalone GDN operator exports."""

from cula.kernels._lazy import resolve

_LAZY = {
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

__all__ = sorted(_LAZY)


def __getattr__(name):
    return resolve(_LAZY, __name__, name)


def __dir__():
    return __all__
