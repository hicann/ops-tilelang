# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""TileLang Ascend kernel for fused DiT gate + residual + LayerNorm + scale/shift."""

from dataclasses import dataclass

import tilelang
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S

BLOCK_M = 2
_UB_BUDGET_BYTES = 240 * 1024  # 248 KiB physical UB with an 8 KiB margin
_ROW_BYTES_PER_HIDDEN = 14  # seven bf16 row buffers (five inputs, two outputs)
_BIAS_BYTES_PER_HIDDEN = 4  # one fp32 bias vector per provided bias


def _plan_num_stages(hidden: int, num_biases: int) -> int:
    """Return the pipeline depth for ``hidden`` columns and ``num_biases`` resident fp32 biases."""

    task_bytes = BLOCK_M * hidden * _ROW_BYTES_PER_HIDDEN
    bias_bytes = num_biases * hidden * _BIAS_BYTES_PER_HIDDEN
    if 2 * task_bytes + bias_bytes <= _UB_BUDGET_BYTES:
        return 2
    if task_bytes + bias_bytes <= _UB_BUDGET_BYTES:
        return 1
    raise ValueError(
        f'hidden={hidden} with {num_biases} biases needs {task_bytes + bias_bytes} bytes of UB per task, '
        f'exceeding the {_UB_BUDGET_BYTES} byte budget.'
    )


def max_hidden_size(num_biases: int = 0) -> int:
    """Return the largest 64-aligned hidden size whose two-row task and biases fit the UB budget."""

    bytes_per_hidden = BLOCK_M * _ROW_BYTES_PER_HIDDEN + num_biases * _BIAS_BYTES_PER_HIDDEN
    return _UB_BUDGET_BYTES // bytes_per_hidden // 64 * 64


def get_fused_dit_gate_residual_layernorm_scale_shift_kernel(
    hidden: int,
    gss_stride_s: int,
    eps: float,
    num_cores: int,
    *,
    has_gate_bias: bool = False,
    has_scale_bias: bool = False,
    has_shift_bias: bool = False,
):
    """Build the kernel for ``hidden`` columns; ``gss_stride_s`` is the row stride of gate/scale/shift."""

    num_biases = int(has_gate_bias) + int(has_scale_bias) + int(has_shift_bias)
    return fused_dit_gate_residual_layernorm_scale_shift_kernel(
        hidden,
        gss_stride_s,
        eps,
        num_cores,
        BLOCK_M,
        _plan_num_stages(hidden, num_biases),
        has_gate_bias,
        has_scale_bias,
        has_shift_bias,
    )


@dataclass(frozen=True)
class _Traits:
    """Compile-time constants shared by the prim func and its helper macros."""

    block_m: int
    d: int
    eps: float
    has_gate_bias: bool
    has_scale_bias: bool
    has_shift_bias: bool


@dataclass(frozen=True)
class _Args:
    """Runtime tensors and dynamic symbols of one kernel invocation."""

    x: object
    residual: object
    gate: object
    scale: object
    shift: object
    gate_bias: object
    scale_bias: object
    shift_bias: object
    residual_out: object
    y: object
    seqlen: object
    total_rows: object


@dataclass(frozen=True)
class _Buffers:
    """UB buffers for one task; each ``*_bias_ub`` is ``None`` when its bias is absent."""

    x_ub: object
    residual_ub: object
    gate_ub: object
    scale_ub: object
    shift_ub: object
    residual_out_ub: object
    y_ub: object
    stats_ub: object
    gate_bias_ub: object
    scale_bias_ub: object
    shift_bias_ub: object


def _alloc_buffers(tr: _Traits) -> _Buffers:
    """Allocate the UB row buffers and the optional fp32 bias vectors."""

    return _Buffers(
        x_ub=T.alloc_shared((tr.block_m, tr.d), 'bfloat16'),
        residual_ub=T.alloc_shared((tr.block_m, tr.d), 'bfloat16'),
        gate_ub=T.alloc_shared((tr.block_m, tr.d), 'bfloat16'),
        scale_ub=T.alloc_shared((tr.block_m, tr.d), 'bfloat16'),
        shift_ub=T.alloc_shared((tr.block_m, tr.d), 'bfloat16'),
        residual_out_ub=T.alloc_shared((tr.block_m, tr.d), 'bfloat16'),
        y_ub=T.alloc_shared((tr.block_m, tr.d), 'bfloat16'),
        stats_ub=T.alloc_shared((tr.block_m, 2), 'float32'),
        gate_bias_ub=T.alloc_shared((tr.d,), 'float32') if tr.has_gate_bias else None,
        scale_bias_ub=T.alloc_shared((tr.d,), 'float32') if tr.has_scale_bias else None,
        shift_bias_ub=T.alloc_shared((tr.d,), 'float32') if tr.has_shift_bias else None,
    )


@T.macro
def _load_bf16_as_fp32(ub, r: int, off: int):
    return S.vcvt(S.vld(ub[r, off], dist='UNPK_B16'), T.float32, part=0)


@T.macro
def _load_biases(tr, ub, args):
    # Read-only fp32 bias vectors are loaded once before the task loop.
    if tr.has_gate_bias:
        T.copy(args.gate_bias[: tr.d], ub.gate_bias_ub[: tr.d])
    if tr.has_scale_bias:
        T.copy(args.scale_bias[: tr.d], ub.scale_bias_ub[: tr.d])
    if tr.has_shift_bias:
        T.copy(args.shift_bias[: tr.d], ub.shift_bias_ub[: tr.d])


@T.macro
def _load_rows(tr, ub, args, batch_id, seq_id0, row_base):
    if seq_id0 + tr.block_m <= args.seqlen:
        T.copy(args.x[batch_id, seq_id0 : seq_id0 + tr.block_m, : tr.d], ub.x_ub[: tr.block_m, : tr.d])
        T.copy(args.residual[batch_id, seq_id0 : seq_id0 + tr.block_m, : tr.d], ub.residual_ub[: tr.block_m, : tr.d])
        T.copy(args.gate[batch_id, seq_id0 : seq_id0 + tr.block_m, : tr.d], ub.gate_ub[: tr.block_m, : tr.d])
        T.copy(args.scale[batch_id, seq_id0 : seq_id0 + tr.block_m, : tr.d], ub.scale_ub[: tr.block_m, : tr.d])
        T.copy(args.shift[batch_id, seq_id0 : seq_id0 + tr.block_m, : tr.d], ub.shift_ub[: tr.block_m, : tr.d])
    else:
        # The last task of a batch may be a single row; index each row on its own.
        for r in T.serial(tr.block_m):
            row = row_base + r
            if row < args.total_rows:
                b_id = row // args.seqlen
                s_id = row % args.seqlen
                T.copy(args.x[b_id, s_id, : tr.d], ub.x_ub[r, : tr.d])
                T.copy(args.residual[b_id, s_id, : tr.d], ub.residual_ub[r, : tr.d])
                T.copy(args.gate[b_id, s_id, : tr.d], ub.gate_ub[r, : tr.d])
                T.copy(args.scale[b_id, s_id, : tr.d], ub.scale_ub[r, : tr.d])
                T.copy(args.shift[b_id, s_id, : tr.d], ub.shift_ub[r, : tr.d])


@T.macro
def _row_residual(tr, ub, r, off):
    x_vec = _load_bf16_as_fp32(ub.x_ub, r, off)
    gate_vec = _load_bf16_as_fp32(ub.gate_ub, r, off)
    if tr.has_gate_bias:
        gate_vec = S.vadd(gate_vec, S.vld(ub.gate_bias_ub[off]))
    res_vec = _load_bf16_as_fp32(ub.residual_ub, r, off)
    return S.vadd(S.vmul(x_vec, gate_vec), res_vec)


@T.macro
def _accumulate_rows(tr, ub, args, row_base, zero, vec_full):
    for r in T.serial(tr.block_m):
        row = row_base + r
        if row < args.total_rows:
            acc_sum = S.alloc_var(T.float32)
            acc_sq = S.alloc_var(T.float32)
            acc_sum = zero
            acc_sq = zero
            for vec in range(tr.d // 64):
                off = vec * 64
                r_vec = _row_residual(tr, ub, r, off)
                S.vsts(ub.residual_out_ub[r, off], S.vcvt(r_vec, T.bfloat16), dist='PK_B32')
                acc_sum = S.vadd(acc_sum, r_vec, vec_full)
                acc_sq = S.vadd(acc_sq, S.vmul(r_vec, r_vec), vec_full)
            S.vsts(ub.stats_ub[r, 0], S.vdupv(S.vcadd(acc_sum), vec_full), dist='ONEPT_B32')
            S.vsts(ub.stats_ub[r, 1], S.vdupv(S.vcadd(acc_sq), vec_full), dist='ONEPT_B32')


@T.macro
def _normalize_vec(tr, ub, r, off, mean, inv_std):
    r_vec = _row_residual(tr, ub, r, off)
    scale_vec = _load_bf16_as_fp32(ub.scale_ub, r, off)
    if tr.has_scale_bias:
        scale_vec = S.vadd(scale_vec, S.vld(ub.scale_bias_ub[off]))
    shift_vec = _load_bf16_as_fp32(ub.shift_ub, r, off)
    if tr.has_shift_bias:
        shift_vec = S.vadd(shift_vec, S.vld(ub.shift_bias_ub[off]))
    norm_vec = S.vmul(S.vsub(r_vec, mean), inv_std)
    y_vec = S.vadd(S.vmul(norm_vec, S.vadds(scale_vec, 1.0)), shift_vec)
    S.vsts(ub.y_ub[r, off], S.vcvt(y_vec, T.bfloat16), dist='PK_B32')


@T.macro
def _normalize_rows(tr, ub, args, row_base, vec_full):
    for r in T.serial(tr.block_m):
        row = row_base + r
        if row < args.total_rows:
            sum_v = S.vld(ub.stats_ub[r, 0], dist='BRC_B32')
            sum_sq_v = S.vld(ub.stats_ub[r, 1], dist='BRC_B32')
            mean = S.vmuls(sum_v, 1.0 / tr.d)
            mean_sq = S.vmuls(sum_sq_v, 1.0 / tr.d)
            var = S.vmaxs(S.vsub(mean_sq, S.vmul(mean, mean)), 0.0)
            inv_std = S.vdiv(S.vdup(1.0, T.float32, vec_full), S.vsqrt(S.vadds(var, tr.eps)))
            for vec in range(tr.d // 64):
                _normalize_vec(tr, ub, r, vec * 64, mean, inv_std)


@T.macro
def _compute_rows(tr, ub, args, row_base):
    with T.SimdVF():
        vec_full = S.pset(32, 'PAT_ALL')
        zero = S.vdup(0.0, T.float32, vec_full)
        _accumulate_rows(tr, ub, args, row_base, zero, vec_full)
        S.mem_bar('VST_VLD')
        _normalize_rows(tr, ub, args, row_base, vec_full)


@T.macro
def _store_rows(tr, ub, args, batch_id, seq_id0, row_base):
    if seq_id0 + tr.block_m <= args.seqlen:
        T.copy(
            ub.residual_out_ub[: tr.block_m, : tr.d],
            args.residual_out[batch_id, seq_id0 : seq_id0 + tr.block_m, : tr.d],
        )
        T.copy(ub.y_ub[: tr.block_m, : tr.d], args.y[batch_id, seq_id0 : seq_id0 + tr.block_m, : tr.d])
    else:
        for r in T.serial(tr.block_m):
            row = row_base + r
            if row < args.total_rows:
                b_id = row // args.seqlen
                s_id = row % args.seqlen
                T.copy(ub.residual_out_ub[r, : tr.d], args.residual_out[b_id, s_id, : tr.d])
                T.copy(ub.y_ub[r, : tr.d], args.y[b_id, s_id, : tr.d])


@tilelang.jit(
    out_idx=None,
    pass_configs={
        tilelang.PassConfigKey.TIR_DISABLE_VECTORIZE: True,
        tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    },
)
def fused_dit_gate_residual_layernorm_scale_shift_kernel(
    d: int,
    gss_stride_s: int,
    eps: float,
    num_cores: int,
    block_m: int,
    num_stages: int,
    has_gate_bias: bool,
    has_scale_bias: bool,
    has_shift_bias: bool,
):
    batch = T.dynamic('batch')
    seqlen = T.dynamic('seqlen')
    gss_stride_b = T.dynamic('gss_stride_b')
    total_rows = batch * seqlen
    tr = _Traits(block_m, d, eps, has_gate_bias, has_scale_bias, has_shift_bias)

    @T.prim_func
    def _fused_dit_ln(
        x: T.StridedTensor((batch, seqlen, d), (seqlen * d, d, 1), 'bfloat16'),  # type: ignore
        residual: T.StridedTensor((batch, seqlen, d), (seqlen * d, d, 1), 'bfloat16'),  # type: ignore
        gate: T.StridedTensor((batch, seqlen, d), (gss_stride_b, gss_stride_s, 1), 'bfloat16'),  # type: ignore
        scale: T.StridedTensor((batch, seqlen, d), (gss_stride_b, gss_stride_s, 1), 'bfloat16'),  # type: ignore
        shift: T.StridedTensor((batch, seqlen, d), (gss_stride_b, gss_stride_s, 1), 'bfloat16'),  # type: ignore
        gate_bias: T.StridedTensor((d,), (1,), 'float32'),  # type: ignore
        scale_bias: T.StridedTensor((d,), (1,), 'float32'),  # type: ignore
        shift_bias: T.StridedTensor((d,), (1,), 'float32'),  # type: ignore
        residual_out: T.StridedTensor((batch, seqlen, d), (seqlen * d, d, 1), 'bfloat16'),  # type: ignore
        y: T.StridedTensor((batch, seqlen, d), (seqlen * d, d, 1), 'bfloat16'),  # type: ignore
    ) -> None:
        with T.Kernel(num_cores) as core_id:
            args = _Args(
                x, residual, gate, scale, shift, gate_bias, scale_bias, shift_bias, residual_out, y, seqlen, total_rows
            )
            ub = _alloc_buffers(tr)
            T.annotate_buffer_versions(
                {
                    ub.x_ub: num_stages,
                    ub.residual_ub: num_stages,
                    ub.gate_ub: num_stages,
                    ub.scale_ub: num_stages,
                    ub.shift_ub: num_stages,
                    ub.residual_out_ub: num_stages,
                    ub.y_ub: num_stages,
                }
            )
            _load_biases(tr, ub, args)
            for task_id in T.Persistent(
                [T.ceildiv(total_rows, block_m)],
                num_cores,
                core_id,
                group_size=1,
                num_stages=num_stages,
                annotations={'enable_offset': True},
            ):
                row_base = task_id * block_m
                batch_id = row_base // seqlen
                seq_id0 = row_base % seqlen
                _load_rows(tr, ub, args, batch_id, seq_id0, row_base)
                _compute_rows(tr, ub, args, row_base)
                _store_rows(tr, ub, args, batch_id, seq_id0, row_base)

    return _fused_dit_ln
