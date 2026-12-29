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

import importlib

from cula.lightning.la_decode_mtp import linear_attention_decode_mtp
from cula.lightning.la_state_update_kvbuffer import (
    linear_attention_state_update_kvbuffer,
    linear_attention_state_update_kvbuffer_fused,
)
from cula.lightning.la_verify_kvbuffer import linear_attention_verify_kvbuffer
from cula.ops.lightning.decode import linear_attention_decode
from cula.ops.lightning.prefill import (
    LinearAttentionChunkwiseDecayModule,
    get_lightning_attn_prefill_backend_identity,
    lightning_attn_fwd,
    lightning_attn_fwd_varlen,
)

_LAZY_EXPORTS = {
    "LinearAttentionChunkwiseDecay": "cula.ops.lightning.prefill_sm100",
}


def __getattr__(name: str):
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is not None:
        value = getattr(importlib.import_module(module_name), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "LinearAttentionChunkwiseDecay",
    "LinearAttentionChunkwiseDecayModule",
    "get_lightning_attn_prefill_backend_identity",
    "lightning_attn_fwd",
    "lightning_attn_fwd_varlen",
    "linear_attention_decode",
    "linear_attention_decode_mtp",
    "linear_attention_verify_kvbuffer",
    "linear_attention_state_update_kvbuffer",
    "linear_attention_state_update_kvbuffer_fused",
]
