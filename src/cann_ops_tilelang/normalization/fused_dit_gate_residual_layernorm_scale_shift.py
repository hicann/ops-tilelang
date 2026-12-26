# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""Public Ascend interface for fused DiT gate + residual + LayerNorm + scale/shift."""

from __future__ import annotations

import logging

import torch

from cann_ops_tilelang.config import get_num_vector_cores, require_ascend, should_print_kernel_source

from .fused_dit_gate_residual_layernorm_scale_shift_kernel import (
    get_fused_dit_gate_residual_layernorm_scale_shift_kernel,
    max_hidden_size,
)

_LOGGER = logging.getLogger(__name__)


def _validate_tensors(tensors: tuple[tuple[str, torch.Tensor], ...]) -> None:
    for name, tensor in tensors:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f'{name} must be a torch.Tensor.')
        if tensor.dtype != torch.bfloat16:
            raise TypeError(f'{name} must use torch.bfloat16, got {tensor.dtype}.')


def _validate_layout(x: torch.Tensor, tensors: tuple[tuple[str, torch.Tensor], ...], num_biases: int) -> None:
    if x.ndim != 3:
        raise ValueError(f'input must be three-dimensional [batch, num_rows, hidden], got {x.ndim} dimensions.')
    batch, num_rows, hidden = x.shape
    if hidden == 0 or hidden % 64 != 0:
        raise ValueError(f'hidden must be a positive multiple of 64, got {hidden}.')
    if hidden > max_hidden_size(num_biases):
        raise ValueError(
            f'hidden must not exceed {max_hidden_size(num_biases)} with {num_biases} biases, got {hidden}.'
        )
    for name, tensor in tensors:
        if tuple(tensor.shape) != (batch, num_rows, hidden):
            raise ValueError(f'{name} shape must be {(batch, num_rows, hidden)}, got {tuple(tensor.shape)}.')
        if tensor.stride(-1) != 1:
            raise ValueError(f'{name} must have unit stride in the last dimension.')
    for name, tensor in tensors[:2]:
        if not tensor.is_contiguous():
            raise ValueError(f'{name} must be contiguous; make it contiguous upstream.')
    (_, gate), (_, scale), (_, shift) = tensors[2:]
    if not (gate.stride() == scale.stride() == shift.stride()):
        raise ValueError(
            f'gate, scale and shift must share the same strides, '
            f'got {gate.stride()}, {scale.stride()} and {shift.stride()}.'
        )


def _validate_bias(name: str, bias: torch.Tensor | None, hidden: int) -> None:
    if bias is None:
        return
    if not isinstance(bias, torch.Tensor):
        raise TypeError(f'{name} must be a torch.Tensor.')
    shape_ok = bias.shape in ((hidden,), (1, hidden))
    if not shape_ok:
        raise ValueError(f'{name} must have shape [{hidden}] or [1, {hidden}], got {tuple(bias.shape)}.')
    if bias.dtype != torch.float32:
        raise TypeError(f'{name} must use torch.float32, got {bias.dtype}.')
    if not bias.is_contiguous():
        raise ValueError(f'{name} must be contiguous; make it contiguous upstream.')


def _validate_inputs(
    x: torch.Tensor,
    residual: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    gate_bias: torch.Tensor | None,
    scale_bias: torch.Tensor | None,
    shift_bias: torch.Tensor | None,
    eps: float,
) -> None:
    if not eps > 0:
        raise ValueError(f'eps must be a positive number, got {eps}.')
    tensors = (('input', x), ('residual', residual), ('gate', gate), ('scale', scale), ('shift', shift))
    biases = (('gate_bias', gate_bias), ('scale_bias', scale_bias), ('shift_bias', shift_bias))
    _validate_tensors(tensors)
    _validate_layout(x, tensors, sum(bias is not None for _, bias in biases))
    for name, bias in biases:
        _validate_bias(name, bias, x.shape[-1])


def _fused_dit_gate_residual_layernorm_scale_shift_impl(
    x: torch.Tensor,
    residual: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    gate_bias: torch.Tensor | None,
    scale_bias: torch.Tensor | None,
    shift_bias: torch.Tensor | None,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_inputs(x, residual, gate, scale, shift, gate_bias, scale_bias, shift_bias, eps)
    require_ascend()
    residual_out = torch.empty_like(x)
    norm_out = torch.empty_like(x)
    if x.numel() == 0:
        return residual_out, norm_out

    kernel = get_fused_dit_gate_residual_layernorm_scale_shift_kernel(
        x.shape[-1],
        gate.stride(1),
        eps,
        get_num_vector_cores(),
        has_gate_bias=gate_bias is not None,
        has_scale_bias=scale_bias is not None,
        has_shift_bias=shift_bias is not None,
    )
    if should_print_kernel_source():
        _LOGGER.info('%s', kernel.get_kernel_source())
    # Absent biases are never read by the kernel; pass an unread fp32 vector of the declared shape in their slot.
    empty = torch.empty(x.shape[-1], dtype=torch.float32, device=x.device)
    # A [1, hidden] bias is passed to the kernel as its contiguous [hidden] view.
    gate_bias = gate_bias.view(-1) if gate_bias is not None else empty
    scale_bias = scale_bias.view(-1) if scale_bias is not None else empty
    shift_bias = shift_bias.view(-1) if shift_bias is not None else empty
    kernel(
        x,
        residual,
        gate,
        scale,
        shift,
        gate_bias,
        scale_bias,
        shift_bias,
        residual_out,
        norm_out,
    )
    return residual_out, norm_out


@torch.library.custom_op('cann_ops_tilelang::fused_dit_gate_residual_layernorm_scale_shift', mutates_args=())
def fused_dit_gate_residual_layernorm_scale_shift(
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
    """Return ``(residual_out, norm_out)`` of the fused DiT AdaLN block.

    With ``r = x * (gate + gate_bias) + residual`` computed in fp32, returns
    ``residual_out = bfloat16(r)`` and
    ``norm_out = bfloat16((r - mean) / sqrt(var + eps) * (1 + scale + scale_bias) + shift + shift_bias)``.
    ``gate_bias``, ``scale_bias`` and ``shift_bias`` are optional fp32 vectors of ``hidden`` elements.
    With a compatible torch_npu, supports inference with
    ``torch.compile(..., backend='npugraph_ex', fullgraph=True, dynamic=False)``
    through the registered custom operator. No autograd formula is registered.
    """
    return _fused_dit_gate_residual_layernorm_scale_shift_impl(
        x, residual, gate, scale, shift, gate_bias, scale_bias, shift_bias, eps
    )


@fused_dit_gate_residual_layernorm_scale_shift.register_fake
def _fused_dit_gate_residual_layernorm_scale_shift_fake(
    x, residual, gate, scale, shift, gate_bias=None, scale_bias=None, shift_bias=None, eps=1e-6
):
    _validate_inputs(x, residual, gate, scale, shift, gate_bias, scale_bias, shift_bias, eps)
    return torch.empty_like(x), torch.empty_like(x)
