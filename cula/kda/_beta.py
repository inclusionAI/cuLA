# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch


def beta_sigmoid_fwd(beta: torch.Tensor, *, scale: float) -> torch.Tensor:
    return torch.sigmoid(beta) * scale


def beta_sigmoid_bwd(beta: torch.Tensor, grad: torch.Tensor, *, scale: float) -> torch.Tensor:
    sigmoid = torch.sigmoid(beta)
    return grad * (scale * sigmoid * (1.0 - sigmoid))
