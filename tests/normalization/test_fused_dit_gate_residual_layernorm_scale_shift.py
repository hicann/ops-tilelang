# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import sys
from dataclasses import dataclass

import pytest
import torch

import cann_ops_tilelang
from cann_ops_tilelang.config import (
    clear_runtime_caches,
    get_device,
    get_num_vector_cores,
    reset_runtime_config,
    set_num_ai_cores,
)
from cann_ops_tilelang.normalization.fused_dit_gate_residual_layernorm_scale_shift_kernel import (
    _plan_num_stages,
    max_hidden_size,
)
from tests.normalization.fused_dit_gate_residual_layernorm_scale_shift_ref import (
    fused_dit_gate_residual_layernorm_scale_shift_ref,
)
from tests.tensor.gather_graph_utils import profile_npu_call
from tests.tensor.gather_graph_utils import reset_compile_cache as reset_compile_cache
from tests.testing.bench import make_param_id
from tests.testing.generator import generate_samples, get_test_level

pytestmark = pytest.mark.npu

_EPS = 1e-6
_OP = cann_ops_tilelang.fused_dit_gate_residual_layernorm_scale_shift
# Long-tail precision standard keyed by output dtype; the operator only emits bfloat16.
_TOLERANCE = {torch.bfloat16: {'atol': 4e-3, 'rtol': 1e-2}}


def generate_test_params(level: int) -> list[dict]:
    if level == 0:
        return [
            {'batch': 1, 'num_rows': 4096, 'hidden': 3072},
            {'batch': 2, 'num_rows': 8192, 'hidden': 3072},
        ]
    params = generate_samples(
        level,
        batch=[1, 2],
        num_rows=[2, 131, 4096],
        hidden=[64, 192, 1024, 3072, 7168],
        biases=[0, 1],
    )
    # Three fp32 biases only fit next to a one-row task up to this hidden size.
    return [p for p in params if not (p['biases'] and p['hidden'] > max_hidden_size(3))]


def _make_inputs(batch: int, num_rows: int, hidden: int, magnitude: float = 1.0, mean_shift: float = 0.0):
    """Return the five inputs; gate, scale and shift are the first three chunks of a six-chunk temb."""
    device = get_device()
    shape = (batch, num_rows, hidden)
    x = torch.randn(shape, dtype=torch.bfloat16, device=device) * magnitude
    residual = torch.randn(shape, dtype=torch.bfloat16, device=device) * magnitude + mean_shift
    temb = torch.randn((batch, num_rows, 6, hidden), dtype=torch.bfloat16, device=device)
    gate, scale, shift = (chunk.squeeze(2) for chunk in temb.chunk(6, dim=2)[:3])
    return x, residual, gate, scale, shift


def _make_biases(hidden: int, enabled: int = 1) -> dict:
    """Return the bias keyword arguments; all three are provided together or none of them."""
    if not enabled:
        return {}
    device = get_device()
    return {
        name: torch.randn(hidden, dtype=torch.float32, device=device)
        for name in ('gate_bias', 'scale_bias', 'shift_bias')
    }


def _make_constant_inputs(batch, num_rows, hidden, input_value, residual_rows, gate_value, scale_value, shift_value):
    device = get_device()
    shape = (batch, num_rows, hidden)
    x = torch.full(shape, input_value, dtype=torch.bfloat16, device=device)
    residual = residual_rows.to(torch.bfloat16).repeat(batch * num_rows, 1).reshape(shape).contiguous()
    temb = torch.empty((batch, num_rows, 6, hidden), dtype=torch.bfloat16, device=device)
    for chunk, value in zip(temb.chunk(6, dim=2)[:3], (gate_value, scale_value, shift_value), strict=True):
        chunk.fill_(value)
    gate, scale, shift = (chunk.squeeze(2) for chunk in temb.chunk(6, dim=2)[:3])
    return x, residual, gate, scale, shift


def _assert_outputs(residual_out, norm_out, inputs, params, **biases):
    batch, num_rows, hidden = params['batch'], params['num_rows'], params['hidden']
    residual_ref, norm_ref = fused_dit_gate_residual_layernorm_scale_shift_ref(*inputs, eps=_EPS, **biases)
    for name, out, ref in (('residual_out', residual_out, residual_ref), ('norm_out', norm_out, norm_ref)):
        assert out.shape == (batch, num_rows, hidden), name
        assert out.dtype == torch.bfloat16 and out.is_contiguous() and out.is_npu, name
        torch.testing.assert_close(
            out, ref, msg=lambda message, name=name: f'{name}: {message}', **_TOLERANCE[out.dtype]
        )


@pytest.mark.parametrize('params', generate_test_params(get_test_level()), ids=make_param_id)
def test_fused_dit_gate_residual_layernorm_scale_shift(params):
    biases = _make_biases(params['hidden'], params.get('biases', 0))
    inputs = _make_inputs(**{key: value for key, value in params.items() if key != 'biases'})
    tensors = [*inputs, *biases.values()]
    names = ('input', 'residual', 'gate', 'scale', 'shift', *biases)
    originals = [tensor.clone() for tensor in tensors]
    residual_out, norm_out = _OP(*inputs, eps=_EPS, **biases)
    _assert_outputs(residual_out, norm_out, inputs, params, **biases)
    for name, tensor, original in zip(names, tensors, originals, strict=True):
        assert torch.equal(tensor, original), f'{name} was modified'


@pytest.mark.parametrize(
    'magnitude,mean_shift',
    [
        pytest.param(1.0, 100.0, id='large_mean'),
        pytest.param(100.0, 0.0, id='large_magnitude'),
    ],
)
def test_fused_dit_gate_residual_layernorm_scale_shift_precision_stress(magnitude, mean_shift):
    params = {'batch': 1, 'num_rows': 128, 'hidden': 3072}
    inputs = _make_inputs(magnitude=magnitude, mean_shift=mean_shift, **params)
    residual_out, norm_out = _OP(*inputs, eps=_EPS)
    _assert_outputs(residual_out, norm_out, inputs, params)


def test_fused_dit_gate_residual_layernorm_scale_shift_exact_modulation():
    """scale=-1 cancels the normalized term, so norm_out must equal shift bit for bit."""
    hidden = 3072
    pattern = torch.tensor([1.0, -1.0], device=get_device()).repeat(hidden // 2)
    inputs = _make_constant_inputs(1, 4, hidden, 1.0, pattern.unsqueeze(0), 2.0, -1.0, 0.5)
    residual_out, norm_out = _OP(*inputs, eps=_EPS)
    assert torch.equal(norm_out, torch.full_like(norm_out, 0.5))
    assert torch.equal(residual_out, (pattern + 2.0).to(torch.bfloat16).repeat(4, 1).reshape(residual_out.shape))


def test_fused_dit_gate_residual_layernorm_scale_shift_zero_variance_row():
    """A constant row normalizes to zero, so norm_out must equal shift."""
    hidden = 3072
    constant = torch.full((1, hidden), 1.5, device=get_device())
    inputs = _make_constant_inputs(1, 2, hidden, 0.0, constant, 3.0, 0.25, -0.75)
    residual_out, norm_out = _OP(*inputs, eps=_EPS)
    assert torch.equal(residual_out, inputs[1])
    torch.testing.assert_close(norm_out, torch.full_like(norm_out, -0.75), atol=1e-3, rtol=0.0)


def test_fused_dit_gate_residual_layernorm_scale_shift_empty_rows():
    inputs = _make_inputs(1, 0, 3072)
    residual_out, norm_out = _OP(*inputs, eps=_EPS)
    assert residual_out.shape == norm_out.shape == (1, 0, 3072)
    assert residual_out.dtype == norm_out.dtype == torch.bfloat16


def test_fused_dit_gate_residual_layernorm_scale_shift_registered_op():
    inputs = _make_inputs(1, 64, 1024)
    expected = _OP(*inputs, eps=_EPS)
    outputs = torch.ops.cann_ops_tilelang.fused_dit_gate_residual_layernorm_scale_shift(*inputs, eps=_EPS)
    for out, ref in zip(outputs, expected, strict=True):
        assert torch.equal(out, ref)


def test_fused_dit_gate_residual_layernorm_scale_shift_opcheck():
    inputs = _make_inputs(1, 2, 64)
    biases = _make_biases(64)
    torch.library.opcheck(_OP, inputs, kwargs={'eps': _EPS}, test_utils=('test_schema', 'test_faketensor'))
    torch.library.opcheck(
        _OP, (*inputs, *biases.values()), kwargs={'eps': _EPS}, test_utils=('test_schema', 'test_faketensor')
    )


def _invalid_tensor_cases() -> list:
    hidden = 64
    cases = []

    def add(name, mutate, error, match):
        cases.append(pytest.param(mutate, error, match, id=name))

    # A non-tensor argument is rejected by the dispatcher before reaching the validation.
    add('input_not_tensor', lambda t: t.__setitem__(0, 1.0), (TypeError, RuntimeError), '')
    add('input_fp16', lambda t: t.__setitem__(0, t[0].to(torch.float16)), TypeError, 'input must use torch.bfloat16')
    add('input_2d', lambda t: t.__setitem__(0, t[0][0]), ValueError, 'input must be three-dimensional')
    add(
        'hidden_not_multiple_of_64',
        lambda t: [t.__setitem__(i, v[:, :, :32].contiguous()) for i, v in enumerate(t[:5])],
        ValueError,
        'hidden must be a positive multiple of 64',
    )
    add(
        'hidden_too_large',
        lambda t: t.__setitem__(
            0, torch.empty((1, 2, max_hidden_size() + 64), dtype=torch.bfloat16, device=get_device())
        ),
        ValueError,
        'hidden must not exceed',
    )
    add(
        'bias_hidden_too_large',
        lambda t: t.__setitem__(
            0, torch.empty((1, 2, max_hidden_size(3) + 64), dtype=torch.bfloat16, device=get_device())
        ),
        ValueError,
        'hidden must not exceed',
    )
    add(
        'input_non_contiguous',
        lambda t: t.__setitem__(
            0, torch.empty((1, 2, 2 * hidden), dtype=torch.bfloat16, device=get_device())[:, :, :hidden]
        ),
        ValueError,
        'input must be contiguous',
    )
    add('gate_shape_mismatch', lambda t: t.__setitem__(2, t[2][:, :1]), ValueError, 'gate shape must be')
    return cases


def _invalid_stride_bias_cases() -> list:
    cases = []

    def add(name, mutate, error, match):
        cases.append(pytest.param(mutate, error, match, id=name))

    add(
        'gate_contiguous',
        lambda t: t.__setitem__(2, t[2].contiguous()),
        ValueError,
        'gate, scale and shift must share the same strides',
    )
    add(
        'gate_bias_fp16',
        lambda t: t.__setitem__(5, t[5].to(torch.float16)),
        TypeError,
        'gate_bias must use torch.float32',
    )
    add('scale_bias_wrong_shape', lambda t: t.__setitem__(6, t[6][:1]), ValueError, 'scale_bias must have shape')
    add(
        'scale_bias_first_dim_not_one',
        lambda t: t.__setitem__(6, t[6].unsqueeze(0).repeat(2, 1)),
        ValueError,
        'scale_bias must have shape',
    )
    return cases


def _invalid_input_cases() -> list:
    return _invalid_tensor_cases() + _invalid_stride_bias_cases()


@pytest.mark.parametrize('mutate,error,match', _invalid_input_cases())
def test_fused_dit_gate_residual_layernorm_scale_shift_rejects_invalid_inputs(mutate, error, match):
    inputs = [*_make_inputs(1, 2, 64), *_make_biases(64).values()]
    mutate(inputs)
    with pytest.raises(error, match=match):
        _OP(*inputs[:5], gate_bias=inputs[5], scale_bias=inputs[6], shift_bias=inputs[7], eps=_EPS)


def test_fused_dit_gate_residual_layernorm_scale_shift_rejects_non_positive_eps():
    inputs = _make_inputs(1, 2, 64)
    for eps in (0.0, -1e-6, float('nan')):
        with pytest.raises(ValueError, match='eps must be a positive number'):
            _OP(*inputs, eps=eps)


def test_fused_dit_gate_residual_layernorm_scale_shift_ub_plan():
    """The pipeline plan is correctness-critical (UB capacity) and host-only."""
    assert max_hidden_size() == 8768
    assert max_hidden_size(3) == 6144
    assert _plan_num_stages(3072, 0) == 2
    assert _plan_num_stages(3072, 3) == 2
    assert _plan_num_stages(7168, 0) == 1
    assert _plan_num_stages(4352, 3) == 1
    assert _plan_num_stages(max_hidden_size(), 0) == 1
    with pytest.raises(ValueError, match='exceeding'):
        _plan_num_stages(max_hidden_size() + 64, 0)
    with pytest.raises(ValueError, match='exceeding'):
        _plan_num_stages(max_hidden_size(3) + 64, 3)


# ---------------------------------------------------------------------------
# WAN-style strided modulation inputs.
# ---------------------------------------------------------------------------

_HIDDEN_DIM = 3072

# (batch, seq_len) sweep exercising the WAN temb layout.
_WAN_SHAPES = [
    (1, 1920),
    (1, 768),
    (2, 1920),
    (2, 768),
    (4, 1920),
]


@dataclass(frozen=True)
class _WanModulation:
    """Strided gate/scale/shift plus their fp32 biases for the WAN temb layout."""

    gate: torch.Tensor
    scale: torch.Tensor
    shift: torch.Tensor
    gate_bias: torch.Tensor
    scale_bias: torch.Tensor
    shift_bias: torch.Tensor


def _wan_modulation(batch, seq_len, hidden):
    """Build WAN-style strided gate/scale/shift plus their fp32 biases.

    WAN keeps six per-channel modulation rows in a ``(1, 6, hidden)`` fp32
    table and adds a per-token ``(B, S, 6, hidden)`` bf16 ``temb`` split with
    ``temb.chunk(6, dim=2)``. Rows 5/1/0 are the gate/scale/shift consumed by
    this operator; the matching table rows become their biases.
    """
    device = get_device()
    table = torch.randn((1, 6, hidden), dtype=torch.float32, device=device)
    temb = torch.randn((batch, seq_len, 6, hidden), dtype=torch.bfloat16, device=device)
    gate, scale, shift = temb[:, :, 5, :], temb[:, :, 1, :], temb[:, :, 0, :]
    gate_bias, scale_bias, shift_bias = table[0, 5, :], table[0, 1, :], table[0, 0, :]
    return _WanModulation(gate, scale, shift, gate_bias, scale_bias, shift_bias)


def _run_wan_strided(batch, seq_len):
    torch.manual_seed(42)
    x = torch.randn((batch, seq_len, _HIDDEN_DIM), dtype=torch.bfloat16, device=get_device())
    residual = torch.randn_like(x)
    mod = _wan_modulation(batch, seq_len, _HIDDEN_DIM)
    inputs = (x, residual, mod.gate, mod.scale, mod.shift)
    bias_kwargs = {'gate_bias': mod.gate_bias, 'scale_bias': mod.scale_bias, 'shift_bias': mod.shift_bias}
    residual_out, norm_out = _OP(*inputs, eps=_EPS, **bias_kwargs)
    residual_ref, norm_ref = fused_dit_gate_residual_layernorm_scale_shift_ref(*inputs, eps=_EPS, **bias_kwargs)
    for out, ref in ((residual_out, residual_ref), (norm_out, norm_ref)):
        torch.testing.assert_close(out, ref, **_TOLERANCE[out.dtype])


@pytest.mark.parametrize('batch,seq_len', _WAN_SHAPES)
def test_wan_strided_modulation(batch, seq_len):
    _run_wan_strided(batch, seq_len)


def test_odd_num_rows():
    _run_wan_strided(1, 769)


@pytest.mark.usefixtures('reset_compile_cache')
@torch.inference_mode()
@pytest.mark.parametrize(
    'hidden,biases',
    [
        pytest.param(1024, 0, id='two_stage_pipeline'),
        pytest.param(7168, 0, id='single_stage_pipeline'),
        pytest.param(3072, 1, id='two_stage_pipeline_with_biases'),
    ],
)
def test_fused_dit_gate_residual_layernorm_scale_shift_compile(hidden, biases):
    bias_kwargs = _make_biases(hidden, biases)
    inputs = _make_inputs(1, 64, hidden)
    compiled = torch.compile(_OP, backend='npugraph_ex', fullgraph=True, dynamic=False)
    for step in range(3):
        if step == 1:
            # Refresh values while keeping the storage unchanged.
            for tensor in inputs:
                tensor.add_(0.5)
        elif step == 2:
            inputs = _make_inputs(1, 64, hidden)
        expected = fused_dit_gate_residual_layernorm_scale_shift_ref(*inputs, eps=_EPS, **bias_kwargs)
        outputs, events = profile_npu_call(compiled, *inputs, eps=_EPS, **bias_kwargs)
        for out, ref in zip(outputs, expected, strict=True):
            torch.testing.assert_close(out, ref, **_TOLERANCE[out.dtype])
        assert events['acl_graph_capture'] or events['acl_graph_replay'], events
        assert not events['fx_run_eagerly'], events
        if step == 1:
            assert events['acl_graph_replay'] > 0, events
        # Graph execution may reuse output storage on the next call.
        del outputs


def _dit_block_model(value, residual, gate, scale, shift):
    """Upstream elementwise op, the fused operator and a downstream elementwise op in one graph."""
    residual_out, norm_out = _OP(value * 0.5, residual, gate, scale, shift, eps=_EPS)
    return norm_out + residual_out


@pytest.mark.usefixtures('reset_compile_cache')
@torch.inference_mode()
def test_fused_dit_gate_residual_layernorm_scale_shift_compile_composition():
    inputs = _make_inputs(1, 64, 3072)
    compiled = torch.compile(_dit_block_model, backend='npugraph_ex', fullgraph=True, dynamic=False)
    for step in range(3):
        if step == 1:
            for tensor in inputs:
                tensor.add_(0.5)
        elif step == 2:
            inputs = _make_inputs(1, 64, 3072)
        value, *rest = inputs
        residual_ref, norm_ref = fused_dit_gate_residual_layernorm_scale_shift_ref(value * 0.5, *rest, eps=_EPS)
        expected = norm_ref + residual_ref
        outputs, events = profile_npu_call(compiled, *inputs)
        torch.testing.assert_close(outputs, expected, **_TOLERANCE[outputs.dtype])
        assert events['acl_graph_capture'] or events['acl_graph_replay'], events
        assert not events['fx_run_eagerly'], events
        if step == 1:
            assert events['acl_graph_replay'] > 0, events
        del outputs


@pytest.mark.usefixtures('reset_compile_cache')
@torch.inference_mode()
def test_fused_dit_gate_residual_layernorm_scale_shift_compile_empty():
    """An empty input keeps its output metadata in the graph and never falls back to eager execution."""
    inputs = _make_inputs(1, 0, 3072)
    compiled = torch.compile(_OP, backend='npugraph_ex', fullgraph=True, dynamic=False)
    outputs, events = profile_npu_call(compiled, *inputs, eps=_EPS)
    for out in outputs:
        assert out.shape == (1, 0, 3072) and out.dtype == torch.bfloat16 and out.is_npu
    assert not events['fx_run_eagerly'], events


@pytest.mark.usefixtures('reset_compile_cache')
@torch.inference_mode()
def test_fused_dit_gate_residual_layernorm_scale_shift_compile_core_config(monkeypatch):
    """A core-config change must recapture the compiled graph with new cores."""
    module = sys.modules['cann_ops_tilelang.normalization.fused_dit_gate_residual_layernorm_scale_shift']
    original = module.get_fused_dit_gate_residual_layernorm_scale_shift_kernel
    launched = []

    def record_kernel(hidden, gss_stride_s, eps, aiv_count, **kwargs):
        launched.append(aiv_count)
        return original(hidden, gss_stride_s, eps, aiv_count, **kwargs)

    monkeypatch.setattr(module, 'get_fused_dit_gate_residual_layernorm_scale_shift_kernel', record_kernel)
    try:
        available = get_num_vector_cores()
        inputs = _make_inputs(1, 64, 1024)
        compiled = torch.compile(_OP, backend='npugraph_ex', fullgraph=True, dynamic=False)

        outputs, events = profile_npu_call(compiled, *inputs, eps=_EPS)
        expected = fused_dit_gate_residual_layernorm_scale_shift_ref(*inputs, eps=_EPS)
        for out, ref in zip(outputs, expected, strict=True):
            torch.testing.assert_close(out, ref, **_TOLERANCE[out.dtype])
        assert events['acl_graph_capture'] and not events['fx_run_eagerly'], events
        assert set(launched) == {available}, launched
        del outputs

        # The configuration API invalidates the compiled graph; the same compiled object recaptures.
        for cores in (2, 4, available):
            launched.clear()
            if cores == 2:
                set_num_ai_cores(1)
            elif cores == 4:
                reset_runtime_config()
                monkeypatch.setenv('OPS_TILELANG_NUM_VECTOR_CORES', '4')
                clear_runtime_caches()
            else:
                monkeypatch.delenv('OPS_TILELANG_NUM_VECTOR_CORES')
                clear_runtime_caches()
            assert get_num_vector_cores() == cores
            outputs, events = profile_npu_call(compiled, *inputs, eps=_EPS)
            assert events['acl_graph_capture'] and not events['fx_run_eagerly'], events
            assert set(launched) == {cores}, launched
            del outputs
    finally:
        reset_runtime_config()


@pytest.mark.benchmark
@pytest.mark.parametrize(
    'params',
    [
        {'batch': 1, 'num_rows': 4096, 'hidden': 3072},
        {'batch': 2, 'num_rows': 8192, 'hidden': 3072},
    ],
    ids=make_param_id,
)
def test_fused_dit_gate_residual_layernorm_scale_shift_benchmark(params, benchmark_timer, benchmark_record):
    inputs = _make_inputs(**params)

    def fn():
        return _OP(*inputs, eps=_EPS)

    time_us = benchmark_timer(fn)

    # I/O bytes: read (input + residual + gate + scale + shift) + write (residual_out + norm_out)
    io_bytes = 7 * inputs[0].numel() * inputs[0].element_size()
    benchmark_record(
        kernel='fused_dit_gate_residual_layernorm_scale_shift',
        operation='fwd',
        params=params,
        time_us=time_us,
        extras={'bandwidth_gbs': io_bytes / 1e9 / (time_us / 1e6)},
    )
