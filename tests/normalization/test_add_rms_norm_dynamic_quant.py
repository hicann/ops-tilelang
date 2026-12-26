# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import pytest
import torch

from cann_ops_tilelang import add_rms_norm_dynamic_quant as op
from cann_ops_tilelang.config import get_device
from tests.attention.graph_test_utils import assert_capture_and_replay, capture_graph_events
from tests.tensor.gather_graph_utils import reset_compile_cache as reset_compile_cache
from tests.testing.bench import make_param_id
from tests.testing.generator import get_test_level
from tests.testing.numeric import count_bytes

pytestmark = pytest.mark.npu


def params(level):
    return [
        {'rows': m, 'hidden': n, 'dtype': dtype}
        for m, n in [(8, 128), (1, 65), (129, 4096)][: level + 1]
        for dtype in ('float16', 'bfloat16')
    ]


def make_inputs(p):
    dtype = getattr(torch, p['dtype'])
    x = torch.randn((p['rows'], p['hidden']), dtype=dtype)
    return x, torch.randn_like(x), torch.randn(p['hidden'], dtype=dtype)


def reference(args):
    x, residual, gamma = args
    summed = x.float() + residual.float()
    value = summed * torch.rsqrt(summed.square().mean(-1, keepdim=True) + 1e-6) * gamma.float()
    scale = value.abs().amax(-1).clamp_min(1e-12) / 127
    return (value / scale[:, None]).half().round().clamp(-127, 127).to(torch.int8), summed.to(x.dtype), scale


def device_args(args):
    return tuple(x.to(get_device()) if isinstance(x, torch.Tensor) else x for x in args)


@pytest.mark.parametrize(
    'p',
    params(get_test_level()) + [{'rows': 1, 'hidden': 1, 'dtype': 'float16'}],
    ids=make_param_id,
)
def test_add_rms_norm_dynamic_quant(p):
    args = make_inputs(p)
    expected = reference(args)
    actual = op(*device_args(args))
    for output, ref in zip(actual, expected, strict=True):
        assert output.device == get_device()
        assert output.dtype == ref.dtype
        if ref.dtype == torch.int8:
            torch.testing.assert_close(output.cpu(), ref, rtol=0, atol=1)
        else:
            torch.testing.assert_close(
                output.cpu(),
                ref,
                rtol=0.008 if ref.dtype == torch.bfloat16 else 0.001,
                atol=0.008 if ref.dtype == torch.bfloat16 else 0.001,
            )


@pytest.mark.parametrize('width', [128, 65, 8193])
def test_add_rms_norm_dynamic_quant_bf16_large_gamma(width):
    # The unnormalized product exceeds FP32 range, but the normalized result is finite.
    x = torch.full((2, width), 1e10, dtype=torch.bfloat16)
    x[1].neg_()
    gamma = torch.full((width,), 1e30, dtype=x.dtype)
    if width % 64:
        gamma[:-1] *= 0.25  # The last valid lane must determine the row scale.
    args = (x, torch.zeros_like(x), gamma)
    expected, expected_sum, expected_scale = reference(args)
    y, summed, scale = (t.cpu() for t in op(*device_args(args)))
    assert torch.isfinite(scale).all()
    torch.testing.assert_close(scale, expected_scale, rtol=1e-5, atol=0)
    torch.testing.assert_close(summed, expected_sum, rtol=0, atol=0)
    torch.testing.assert_close(y, expected, rtol=0, atol=1)
    assert y[:, -1].tolist() == [127, -127]


def test_add_rms_norm_dynamic_quant_width_limit():
    x = torch.ones((1, 16384), device=get_device(), dtype=torch.float16)
    y, summed, scale = op(x, x, x[0])
    torch.testing.assert_close(y.cpu(), torch.full((1, 16384), 127, dtype=torch.int8))
    torch.testing.assert_close(summed.cpu(), torch.full((1, 16384), 2, dtype=torch.float16))
    torch.testing.assert_close(scale.cpu(), torch.tensor([2 / (4 + 1e-6) ** 0.5 / 127]))
    wide = x.new_empty(1, 16385)
    with pytest.raises(ValueError, match='at most 16384'):
        op(wide, wide, wide[0])


def test_add_rms_norm_dynamic_quant_contract():
    x = torch.empty((0, 64), device=get_device(), dtype=torch.float16)
    gamma = x.new_ones(64)
    dense = x.new_ones((4, 64))
    with pytest.raises(RuntimeError, match="Unknown keyword argument 'out'"):
        op(dense, dense, gamma, out=dense)
    assert [t.shape for t in op(x, x, gamma)] == [(0, 64), (0, 64), (0,)]
    with pytest.raises((RuntimeError, ValueError), match='device'):
        op(dense, dense, gamma.cpu())
    with pytest.raises(ValueError):
        op(x, x, gamma[:1])

    with pytest.raises(ValueError):
        op(x.float(), x.float(), gamma.float())
    with pytest.raises(ValueError):
        op(x, x, gamma, epsilon=0)
    x = gamma.repeat(2, 2)[:, ::2]
    with pytest.raises(ValueError):
        op(x, x, gamma)
    zeros = gamma.new_zeros(1, gamma.numel())
    y, summed, scale = op(zeros, zeros, gamma)
    assert y.count_nonzero().item() == 0
    assert summed.count_nonzero().item() == 0
    torch.testing.assert_close(scale.cpu(), torch.full((1,), 1e-12 / 127), atol=0, rtol=1e-5)


@pytest.mark.usefixtures('reset_compile_cache')
@torch.inference_mode()
def test_add_rms_norm_dynamic_quant_compile():
    compiled = torch.compile(op, backend='npugraph_ex', fullgraph=True, dynamic=False)
    events = []
    args = make_inputs({'rows': 8, 'hidden': 128, 'dtype': 'float16'})
    inputs = device_args(args)
    for step in range(3):
        if step == 1:
            args[0].neg_()
            inputs[0].copy_(args[0])
        elif step == 2:
            args = make_inputs({'rows': 8, 'hidden': 128, 'dtype': 'float16'})
            inputs = device_args(args)
        expected = reference(args)
        with capture_graph_events(events):
            actual = compiled(*inputs)
        for result in (actual, op(*inputs)):
            torch.testing.assert_close(result[0].cpu(), expected[0], rtol=0, atol=1)
            torch.testing.assert_close(result[1].cpu(), expected[1], rtol=0.001, atol=0.001)
            torch.testing.assert_close(result[2].cpu(), expected[2], rtol=0.001, atol=0.001)
        del actual, result
    assert_capture_and_replay(events)


@pytest.mark.usefixtures('reset_compile_cache')
def test_add_rms_norm_dynamic_quant_graph_contract():
    args = device_args(make_inputs({'rows': 2, 'hidden': 65, 'dtype': 'bfloat16'}))
    torch.library.opcheck(op, args, test_utils=('test_schema', 'test_faketensor'))
    x, residual, gamma = args
    with torch.inference_mode():
        compiled = torch.compile(op, backend='npugraph_ex', fullgraph=True, dynamic=False)
        outputs = compiled(x[:0], residual[:0], gamma)
        torch.testing.assert_close(outputs, op(x[:0], residual[:0], gamma))


@pytest.mark.benchmark
@pytest.mark.parametrize('p', params(0), ids=make_param_id)
def test_add_rms_norm_dynamic_quant_benchmark(benchmark_timer, benchmark_record, p):
    args = device_args(make_inputs(p))
    out = op(*args)
    time_us = benchmark_timer(lambda: op(*args))
    size = count_bytes(*(x for x in args if isinstance(x, torch.Tensor)), out)
    benchmark_record(
        kernel='add_rms_norm_dynamic_quant',
        operation='fwd',
        params=p,
        time_us=time_us,
        bandwidth_gbs=size / time_us / 1e3,
    )
