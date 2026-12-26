# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import logging
import math

import torch

from cann_ops_tilelang.config import require_ascend, should_print_kernel_source

from .add_rms_norm_dynamic_quant_kernel import get_add_rms_norm_dynamic_quant_kernel

logger = logging.getLogger(__name__)

_DTYPES = {'float16', 'bfloat16'}


def _validate_tensors(x1, x2, gamma):
    dtype = str(x1.dtype).replace('torch.', '')
    if dtype not in _DTYPES:
        raise ValueError(f'unsupported dtype {dtype}, expect float16/bfloat16')
    if x1.shape != x2.shape or x1.dtype != x2.dtype:
        raise ValueError('x1 and x2 must have identical shape and dtype')
    if str(gamma.dtype).replace('torch.', '') != dtype:
        raise ValueError('gamma dtype must match x1')
    return dtype


def _validate_row(x1, x2, gamma, epsilon):
    if x1.dim() == 0:
        raise ValueError('x1 must have at least one dim')
    width = x1.shape[-1]
    if gamma.shape != (width,):
        raise ValueError(f'gamma shape {tuple(gamma.shape)} must be ({width},)')
    if width > 16384:
        raise ValueError(f'last dimension must be at most 16384 (two 8192-element chunks), got {width}')
    if width == 0:
        raise ValueError('x1 must have a non-empty last dim')
    if not (x1.is_contiguous() and x2.is_contiguous() and gamma.is_contiguous()):
        raise ValueError('x1, x2 and gamma must be contiguous')
    if not isinstance(epsilon, (int, float)) or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError('epsilon must be finite and positive')
    return width


@torch.library.custom_op('cann_ops_tilelang::add_rms_norm_dynamic_quant', mutates_args=())
def add_rms_norm_dynamic_quant(
    x1: torch.Tensor, x2: torch.Tensor, gamma: torch.Tensor, epsilon: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse add + RMSNorm + per-token int8 dynamic quant on Ascend950.

    x1, x2: (..., width) fp16/bf16 contiguous tensors of identical shape/dtype.
    gamma: (width,) same dtype as x1.
    Returns (y int8, xOut same dtype as x1, scaleOut float32 with shape
    x1.shape[:-1]).
    """
    return _add_rms_norm_dynamic_quant_impl(x1, x2, gamma, epsilon)


def _allocate_outputs(x1):
    y = torch.empty(x1.shape, dtype=torch.int8, device=x1.device)
    x_out = torch.empty_like(x1)
    scale_out = torch.empty(x1.shape[:-1], dtype=torch.float32, device=x1.device)
    return y, x_out, scale_out


@add_rms_norm_dynamic_quant.register_fake
def _add_rms_norm_dynamic_quant_fake(x1, x2, gamma, epsilon=1e-6):
    _validate_tensors(x1, x2, gamma)
    _validate_row(x1, x2, gamma, epsilon)
    return _allocate_outputs(x1)


def _add_rms_norm_dynamic_quant_impl(x1, x2, gamma, epsilon):
    require_ascend()
    for tensor in (x1, x2, gamma):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError('expected tensor inputs')
    dtype = _validate_tensors(x1, x2, gamma)
    width = _validate_row(x1, x2, gamma, epsilon)
    rows = x1.numel() // width
    y, x_out, scale_out = _allocate_outputs(x1)
    if rows == 0:
        return y, x_out, scale_out
    kernel = get_add_rms_norm_dynamic_quant_kernel(dtype, width, rows)
    if should_print_kernel_source():
        logger.info('add_rms_norm_dynamic_quant kernel source:\n%s', kernel.get_kernel_source())
    x1v = x1.view(rows, width)
    x2v = x2.view(rows, width) if x2.dim() > 1 else x2.view(1, width)
    yv = y.view(rows, width)
    xov = x_out.view(rows, width)
    kernel(x1v, x2v, gamma, yv, xov, scale_out.view(rows), epsilon)
    return y, x_out, scale_out
