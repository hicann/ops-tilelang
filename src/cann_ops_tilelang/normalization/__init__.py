# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""Normalization operators for Ascend."""

__all__ = [
    'add_rms_norm_dynamic_quant',
    'fused_dit_gate_residual_layernorm_gamma_beta',
    'fused_dit_gate_residual_layernorm_gamma_beta_bwd',
    'fused_dit_gate_residual_layernorm_gamma_beta_quant',
    'fused_dit_gate_residual_layernorm_scale_shift',
    'layer_norm_fn',
    'norm_fn',
]

from .add_rms_norm_dynamic_quant import add_rms_norm_dynamic_quant
from .fused_dit_gate_residual_layernorm import (
    fused_dit_gate_residual_layernorm_gamma_beta,
    fused_dit_gate_residual_layernorm_gamma_beta_quant,
)
from .fused_dit_gate_residual_layernorm_bwd import fused_dit_gate_residual_layernorm_gamma_beta_bwd
from .fused_dit_gate_residual_layernorm_scale_shift import fused_dit_gate_residual_layernorm_scale_shift
from .norm import layer_norm_fn, norm_fn
