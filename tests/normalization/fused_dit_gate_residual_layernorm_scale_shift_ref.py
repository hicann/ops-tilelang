# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""PyTorch reference for fused DiT gate + residual + LayerNorm + scale/shift (tests only)."""

import torch


def fused_dit_gate_residual_layernorm_scale_shift_ref(
    x: torch.Tensor,
    residual: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    gate_bias: torch.Tensor | None = None,
    scale_bias: torch.Tensor | None = None,
    shift_bias: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(residual_out, norm_out)`` computed in fp32 on the input tensors' device.

    Each optional bias is added to its tensor in fp32 before use, matching the kernel contract.
    """

    gate = gate.float() if gate_bias is None else gate.float() + gate_bias.float()
    scale = scale.float() if scale_bias is None else scale.float() + scale_bias.float()
    shift = shift.float() if shift_bias is None else shift.float() + shift_bias.float()
    r = x.float() * gate + residual.float()
    residual_out = r.to(torch.bfloat16)
    mean = r.mean(-1)
    var = ((r * r).mean(-1) - mean * mean).clamp_min(0)
    inv_std = torch.rsqrt(var + eps)
    y = (r - mean.unsqueeze(-1)) * inv_std.unsqueeze(-1) * (1.0 + scale) + shift
    return residual_out, y.to(torch.bfloat16)
