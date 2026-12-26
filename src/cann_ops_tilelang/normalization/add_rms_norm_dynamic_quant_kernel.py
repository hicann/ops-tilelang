# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""AddRmsNormDynamicQuant TileLang Ascend950 (AscendC backend) implementation.

y, xOut, scaleOut = quantize(rmsnorm(x1 + x2) * gamma), per-token symmetric
int8 dynamic quantization along the last dim (see design.md).

The fused kernel retains the FP32 residual in UB while accumulating row
sums of squares. Normalize before applying gamma: multiplying a large BF16
residual by gamma first can overflow even when the final value is finite.
Reuse the same UB storage for the weighted values, reduce their absolute
maximum, then quantize with the reciprocal of the row scale.

Rows are padded to 64 lanes. Mask the residual and the weighted product
on the final vector so padding cannot affect either reduction.
"""

import tilelang
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S

from cann_ops_tilelang.config import get_num_vector_cores

_UB_BUDGET = 224 * 1024  # 248KB per AIV minus margin (design.md 3.2)


def _pow2floor(x):
    p = 1
    while p * 2 <= x:
        p *= 2
    return p


def _pick_config(rows, width):
    """Select (bm, chunk_width) per design.md 3.1: >=112 tasks, >=8KB bursts, nchunk<=2,
    chunk_width a multiple of 64, UB budget; deterministic."""
    padded_width = ((width + 63) // 64) * 64

    def ub_bytes(bm, chunk_width):
        staging = 2 * 2 * bm * chunk_width * 2  # x1/x2, 2 slots, native dtype
        row_bufs = bm * padded_width * (4 + 2 + 1)  # residual/weighted (f32) + xOut + y(int8)
        gamma = padded_width * 4 if padded_width <= 8192 else padded_width * 2
        misc = bm * 256 + 4 * 256  # partial sums and four FP32 row vectors
        return staging + row_bufs + gamma + misc

    def _floor64(x):
        return max(64, (x // 64) * 64)

    bm = 64
    while bm > 1 and (rows + bm - 1) // bm < 112:
        bm //= 2
    bm = min(bm, max(1, _pow2floor(max(1, 16384 // padded_width))))
    while bm > 1:
        c_stag = _floor64(min(padded_width, 8192 // bm))
        if padded_width <= c_stag:
            chunk_width = padded_width
        elif padded_width <= 2 * c_stag:
            chunk_width = c_stag
        else:
            bm //= 2
            continue
        if ub_bytes(bm, chunk_width) <= _UB_BUDGET:
            return bm, chunk_width
        bm //= 2
    chunk_width = min(padded_width, 8192)
    if ub_bytes(1, chunk_width) > _UB_BUDGET:
        raise ValueError(f'row width {width} exceeds the kernel UB budget')
    return 1, chunk_width


@tilelang.jit(out_idx=None)
def _make_kernel(dtype, width, bm, chunk_width, num_cores):
    padded_width = ((width + 63) // 64) * 64
    nchunk = (padded_width + chunk_width - 1) // chunk_width
    if not 1 <= nchunk <= 2:
        raise ValueError('expected one or two chunks per row')
    has_tail = (width % 64) != 0
    tail_valid = width - (padded_width - 64) if has_tail else 64
    gamma32 = padded_width <= 8192
    rows = T.dynamic('rows')

    @T.macro
    def load_chunk(xa, xb, ua, ub, row0, vm, c: int, slot):
        cs = c * chunk_width
        vc = T.min(chunk_width, width - cs)
        xa_row_end = row0 + vm
        xa_col_end = cs + vc
        T.copy(xa[row0:xa_row_end, cs:xa_col_end], ua[slot, 0:vm, 0:vc])
        xb_row_end = row0 + vm
        xb_col_end = cs + vc
        T.copy(xb[row0:xb_row_end, cs:xb_col_end], ub[slot, 0:vm, 0:vc])

    @T.macro
    def gamma_vec(gu, gu32, off):
        if gamma32:
            return S.vld(gu32[off])
        return S.vcvt(S.vld(gu[off], dist='UNPK_B16'), T.float32, part=0)

    @T.macro
    def pass1_chunk(ua, ub, wu, xou, au, slot, vm):
        c = slot if nchunk == 2 else 0
        cs = c * chunk_width
        cols = chunk_width if c < nchunk - 1 else padded_width - cs
        nv = cols // 64
        nv_full = nv - 1 if (has_tail and c == nchunk - 1) else nv
        last = 1 if (has_tail and c == nchunk - 1) else 0
        for r in T.serial(vm):
            acc = S.alloc_var(T.float32)
            acc = S.vdup(0.0, T.float32) if c == 0 else S.vld(au[r, 0])
            for v in T.serial(nv_full):
                off = cs + v * 64
                a = S.vcvt(S.vld(ua[slot, r, v * 64], dist='UNPK_B16'), T.float32, part=0)
                b = S.vcvt(S.vld(ub[slot, r, v * 64], dist='UNPK_B16'), T.float32, part=0)
                vv = S.vadd(a, b)
                acc = S.vadd(acc, S.vmul(vv, vv))
                S.vsts(wu[r, off], vv)
                S.vsts(xou[r, off], S.vcvt(vv, dtype), dist='PK_B32')
            if last:
                tail_offset = cs + nv_full * 64
                tm = S.update_mask(tail_valid, 32)
                tail_a = S.vcvt(S.vld(ua[slot, r, nv_full * 64], dist='UNPK_B16'), T.float32, part=0)
                tail_b = S.vcvt(S.vld(ub[slot, r, nv_full * 64], dist='UNPK_B16'), T.float32, part=0)
                tail_sum = S.vadd(tail_a, tail_b, mask=tm)
                acc = S.vadd(acc, S.vmul(tail_sum, tail_sum))
                S.vsts(wu[r, tail_offset], tail_sum)
                S.vsts(xou[r, tail_offset], S.vcvt(tail_sum, dtype), dist='PK_B32')
            S.vsts(au[r, 0], acc)

    @T.macro
    def normalize_rows(wu, rstd_ub, vm):
        # Materialize normalized values before the gamma pass. The compiler must
        # not reassociate the two products when gamma is converted from BF16.
        for r in T.serial(vm):
            rstd = S.vld(rstd_ub[r], dist='BRC_B32')
            for v in T.serial(padded_width // 64):
                off = v * 64
                S.vsts(wu[r, off], S.vmul(S.vld(wu[r, off]), rstd))

    @T.macro
    def weight_rows(wu, gu, gu32, peak_ub, vm):
        full = width // 64
        for r in T.serial(vm):
            peak = S.alloc_var(T.float32)
            peak = S.vdup(0.0, T.float32)
            for v in T.serial(full):
                off = v * 64
                normalized = S.vld(wu[r, off])
                weighted = S.vmul(normalized, gamma_vec(gu, gu32, off))
                peak = S.vmax(peak, S.vabs(weighted))
                S.vsts(wu[r, off], weighted)
            if has_tail:
                tail_off = full * 64
                mask = S.update_mask(tail_valid, 32)
                tail_norm = S.vld(wu[r, tail_off])
                tail_value = S.vmul(tail_norm, gamma_vec(gu, gu32, tail_off), mask=mask)
                peak = S.vmax(peak, S.vabs(tail_value))
                S.vsts(wu[r, tail_off], tail_value)
            S.vsts(peak_ub[r], S.vdupv(S.vcmax(peak)), dist='ONEPT_B32')

    @T.macro
    def quant_task(wu, yu, au, gamma_buffers, su, ssu, smu, kvu, vm, eps):
        gu, gu32 = gamma_buffers
        S.mem_bar('VST_VLD')
        for r in T.serial(vm):
            S.vsts(ssu[r], S.vdupv(S.vcadd(S.vld(au[r, 0]))), dist='ONEPT_B32')
        S.mem_bar('VST_VLD')
        sumsq_v = S.vld(ssu[0])
        rstd_v = S.vdiv(S.vdup(1.0, T.float32), S.vsqrt(S.vadds(S.vmuls(sumsq_v, 1.0 / width), eps)))
        S.vsts(kvu[0], rstd_v)
        S.mem_bar('VST_VLD')
        normalize_rows(wu, kvu, vm)
        S.mem_bar('VST_VLD')
        weight_rows(wu, gu, gu32, smu, vm)
        S.mem_bar('VST_VLD')
        amax_v = S.vld(smu[0])
        scale_v = S.vdiv(S.vmaxs(amax_v, 1e-12), S.vdup(127.0, T.float32))
        kv_v = S.vdiv(S.vdup(1.0, T.float32), scale_v)
        S.vsts(su[0], scale_v)
        S.vsts(kvu[0], kv_v)
        S.mem_bar('VST_VLD')
        for r in T.serial(vm):
            kv = S.vld(kvu[r], dist='BRC_B32')
            for c in range(nchunk):
                cs = c * chunk_width
                for v in range(chunk_width // 64 if c < nchunk - 1 else (padded_width - cs) // 64):
                    q = S.vmul(S.vld(wu[r, cs + v * 64]), kv)
                    S.vsts(
                        yu[r, cs + v * 64],
                        S.vcvt(
                            S.vcvt(q, 'float16', round='ROUND_R', sat=True),
                            T.int8,
                            round='ROUND_R',
                            sat=True,
                        ),
                        dist='PK4_B32',
                    )

    @T.macro
    def accumulate(inputs, row_buffers, slot, valid):
        x1_ub, x2_ub = inputs
        w_ub, xo_ub, acc_ub = row_buffers
        with T.SimdVF():
            pass1_chunk(x1_ub, x2_ub, w_ub, xo_ub, acc_ub, slot, valid)

    @T.macro
    def quantize_and_store(gamma_buffers, row_buffers, quant_buffers, outputs, row, valid, epsilon):
        w_ub, xo_ub, acc_ub = row_buffers
        y_ub, scale_ub, sumsq_ub, m_ub, kv_ub = quant_buffers
        y, x_out, scale_out = outputs
        with T.SimdVF():
            quant_task(w_ub, y_ub, acc_ub, gamma_buffers, scale_ub, sumsq_ub, m_ub, kv_ub, valid, epsilon)
        row_end = row + valid
        T.copy(xo_ub[:valid, :width], x_out[row:row_end, :width])
        T.copy(y_ub[:valid, :width], y[row:row_end, :width])
        T.copy(scale_ub[:valid], scale_out[row:row_end])

    @T.macro
    def prefetch(inputs, staging, task, chunk: int, slot):
        x1, x2 = inputs
        x1_ub, x2_ub = staging
        row = task * bm
        valid = T.min(bm, rows - row)
        load_chunk(x1, x2, x1_ub, x2_ub, row, valid, chunk, slot)

    @T.macro
    def single_chunk_task(
        inputs, staging, gamma_buffers, row_buffers, quant_buffers, outputs, epsilon, task, end, slot
    ):
        if task < end:
            row = task * bm
            valid = T.min(bm, rows - row)
            accumulate(staging, row_buffers, slot, valid)
            if task + 2 < end:
                prefetch(inputs, staging, task + 2, 0, slot)
            quantize_and_store(gamma_buffers, row_buffers, quant_buffers, outputs, row, valid, epsilon)

    @T.macro
    def process_tiles(inputs, staging, gamma_buffers, row_buffers, quant_buffers, outputs, epsilon, start, end):
        prefetch(inputs, staging, start, 0, 0)
        if nchunk == 2:
            prefetch(inputs, staging, start, 1, 1)
            for i in T.serial(end - start):
                task = start + i
                row = task * bm
                valid = T.min(bm, rows - row)
                accumulate(staging, row_buffers, 0, valid)
                if task + 1 < end:
                    prefetch(inputs, staging, task + 1, 0, 0)
                accumulate(staging, row_buffers, 1, valid)
                if task + 1 < end:
                    prefetch(inputs, staging, task + 1, 1, 1)
                quantize_and_store(gamma_buffers, row_buffers, quant_buffers, outputs, row, valid, epsilon)
        else:
            if start + 1 < end:
                prefetch(inputs, staging, start + 1, 0, 1)
            for pair in T.serial(T.ceildiv(end - start, 2)):
                first = start + pair * 2
                single_chunk_task(
                    inputs, staging, gamma_buffers, row_buffers, quant_buffers, outputs, epsilon, first, end, 0
                )
                single_chunk_task(
                    inputs, staging, gamma_buffers, row_buffers, quant_buffers, outputs, epsilon, first + 1, end, 1
                )

    @T.macro
    def load_gamma(gamma, g_ub, g32_ub):
        T.copy(gamma[:width], g_ub[:width])
        with T.SimdVF():
            if gamma32:
                for off in range(0, padded_width, 64):
                    S.vsts(
                        g32_ub[off],
                        S.vcvt(S.vld(g_ub[off], dist='UNPK_B16'), T.float32, part=0),
                    )

    @T.prim_func
    def add_rms_norm_dynamic_quant_kernel(
        x1: T.Tensor((rows, width), dtype),
        x2: T.Tensor((rows, width), dtype),
        gamma: T.Tensor((width,), dtype),
        y: T.Tensor((rows, width), 'int8'),
        x_out: T.Tensor((rows, width), dtype),
        scale_out: T.Tensor((rows,), 'float32'),
        epsilon: T.float32,
    ):
        with T.Kernel(num_cores) as core_id:
            x1_ub = T.alloc_shared((2, bm, chunk_width), dtype)
            x2_ub = T.alloc_shared((2, bm, chunk_width), dtype)
            w_ub = T.alloc_shared((bm, padded_width), 'float32')
            xo_ub = T.alloc_shared((bm, padded_width), dtype)
            y_ub = T.alloc_shared((bm, padded_width), 'int8')
            g_ub = T.alloc_shared((padded_width,), dtype)
            g32_ub = T.alloc_shared((padded_width,), 'float32')
            acc_ub = T.alloc_shared((bm, 64), 'float32')
            scale_ub = T.alloc_shared((64,), 'float32')
            sumsq_ub = T.alloc_shared((64,), 'float32')
            m_ub = T.alloc_shared((64,), 'float32')
            kv_ub = T.alloc_shared((64,), 'float32')

            load_gamma(gamma, g_ub, g32_ub)

            total_tasks = T.ceildiv(rows, bm)
            my = T.ceildiv(total_tasks, num_cores)
            t0 = core_id * my
            t1 = T.min(t0 + my, total_tasks)

            if t0 < t1:
                process_tiles(
                    (x1, x2),
                    (x1_ub, x2_ub),
                    (g_ub, g32_ub),
                    (w_ub, xo_ub, acc_ub),
                    (y_ub, scale_ub, sumsq_ub, m_ub, kv_ub),
                    (y, x_out, scale_out),
                    epsilon,
                    t0,
                    t1,
                )

    return add_rms_norm_dynamic_quant_kernel


def get_add_rms_norm_dynamic_quant_kernel(dtype, width, rows):
    bm, chunk_width = _pick_config(rows, width)
    num_cores = get_num_vector_cores()
    return _make_kernel(dtype, width, bm, chunk_width, num_cores)
