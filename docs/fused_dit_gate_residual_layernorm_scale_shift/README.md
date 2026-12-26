# fused_dit_gate_residual_layernorm_scale_shift

`fused_dit_gate_residual_layernorm_scale_shift` 是 DiT（Diffusion Transformer）中 AdaLN-Zero 模块的前向融合算子：把门控、残差相加、LayerNorm 和 `temb` 调制（scale/shift）合并为一个 kernel，对应 FlashInfer 的同名算子。

记 `r = input * (gate + gate_bias) + residual`（fp32 计算），`mean`、`var` 为 `r` 沿最后一维的均值和方差，算子返回：

```text
residual_out = bfloat16(r)
norm_out     = bfloat16((r - mean) * rsqrt(max(var, 0) + eps) * (1 + scale + scale_bias) + shift + shift_bias)
```

三个 bias 都是可选的 fp32 向量，不传时按 0 处理。

`gate`、`scale`、`shift` 通常是把 `temb` 投影到 `6 × hidden` 后按 `hidden` 切成的 6 个分片中的 3 个，因此它们在行方向以 `6 × hidden` 为步长、互不重叠地共用一块存储；算子直接按调用方给出的行步长读取，不要求调用方重排成连续张量。

算子为纯 Vector（AIV）实现，访存受限：每个元素读取 5 个、写出 2 个 BF16，共 14 字节。在 Ascend 950PR 上实测有效带宽约 1.27 TB/s，与同机纯拷贝的带宽持平。

## 接口

```python
fused_dit_gate_residual_layernorm_scale_shift(
    input, residual, gate, scale, shift,
    gate_bias=None, scale_bias=None, shift_bias=None, eps=1e-6,
)
```

| 参数 | 要求 |
|---|---|
| `input`、`residual` | `[batch, num_rows, hidden]` 的连续 BF16 NPU 张量，只读不修改 |
| `gate`、`scale`、`shift` | 与 `input` 同 shape、同 dtype、同设备的 NPU 张量；末维步长为 1，三者 stride 必须一致（行步长可以不是 `hidden`，例如 `6 × hidden`）；只读不修改 |
| `gate_bias`、`scale_bias`、`shift_bias` | 可选，形状为 `[hidden]` 或 `[1, hidden]` 的连续 FP32 NPU 张量，与 `input` 同设备；只读不修改 |
| `eps` | 加在方差上的正实数，默认 `1e-6` |

所有张量必须在同一块 NPU 上；`hidden` 必须是 64 的正整数倍。kernel 每个任务处理两行，7 个 BF16 行缓冲和已传入的 bias 向量必须放进 240 KiB 的 UB 预算：不传 bias 时 `hidden` 不超过 8768（超过 4352 后自动降为单级流水），传入 3 个 bias 时不超过 6144（超过 3072 后降为单级流水）。`num_rows` 可以是任意非负整数，奇数时最后一个任务只处理一行。空张量（`numel() == 0`）完成校验后直接返回同 shape 的空输出，不启动 kernel。

与 FlashInfer 同名算子的差异：`eps` 对应 FlashInfer 的 `epsilon`；FlashInfer 把行步长写死为 `6 × hidden` 并拒绝连续的 `gate`，本算子按实际步长读取，连续张量同样可用；不提供预分配输出参数（`residual_out`、`norm_out`）和 NVFP4/MXFP8 输出。

精度：统计量基于 fp32 的 `r` 计算，方差采用单遍公式 `E[r²] - mean²` 并截断到 0。按长尾精度标准（BF16 `atol = 4e-3`、`rtol = 1e-2`）与 fp32 PyTorch reference 逐元素比较，全部元素满足容差；`residual_out` 与 reference 逐位一致。已知限制：与 reference 一样，当行均值远大于标准差（均值约 ≥ 1000 且方差约为 1）时，单遍方差会发生 fp32 相消，`norm_out` 偏离真值；该输入范围不在支持范围内。

接口直接注册为 torch 自定义算子 `cann_ops_tilelang::fused_dit_gate_residual_layernorm_scale_shift`，不注册自动求导。配合兼容的 torch_npu，可用于 `torch.compile(backend='npugraph_ex', fullgraph=True, dynamic=False)` 推理；调用 `set_num_ai_cores()`，或修改环境变量 `OPS_TILELANG_NUM_VECTOR_CORES` 后调用 `clear_runtime_caches()`，已编译的图会重新捕获。

其他约束：

- 五个输入张量和输出只接受 BF16，三个 bias 只接受 FP32；
- 非连续的 `input`/`residual`/bias、`gate`/`scale`/`shift` stride 不一致、非法 dtype/device/shape 等直接抛 `TypeError`/`ValueError`，不做静默拷贝或回退；
- `batch`、`num_rows` 和 `gate` 的 batch 步长不参与编译期特化，JIT 缓存只随 `hidden`、`gate` 行步长、`eps`、传入了哪几个 bias 和核数变化；
- 不接受 CPU/CUDA 张量，也不会静默回退。

## 输出

返回 `(residual_out, norm_out)`，二者均为与 `input` 同 shape、同 dtype、同设备的连续 NPU 张量，由接口分配，不与输入共享存储。

## 调用示例

```python
import torch
import torch_npu

from cann_ops_tilelang import fused_dit_gate_residual_layernorm_scale_shift

batch, num_rows, hidden = 1, 4096, 3072
input = torch.randn((batch, num_rows, hidden), dtype=torch.bfloat16, device='npu')
residual = torch.randn((batch, num_rows, hidden), dtype=torch.bfloat16, device='npu')
temb = torch.randn((batch, num_rows, 6, hidden), dtype=torch.bfloat16, device='npu')
gate, scale, shift = (chunk.squeeze(2) for chunk in temb.chunk(6, dim=2)[:3])

residual_out, norm_out = fused_dit_gate_residual_layernorm_scale_shift(input, residual, gate, scale, shift)
```

配合 `torch.compile` 使用时（固定输入形状，在 `torch.inference_mode()` 下执行）：

```python
compiled = torch.compile(
    fused_dit_gate_residual_layernorm_scale_shift,
    backend='npugraph_ex',
    fullgraph=True,
    dynamic=False,
)
with torch.inference_mode():
    residual_out, norm_out = compiled(input, residual, gate, scale, shift)
```

## 测试

在配置好 Ascend 环境并安装本仓库后，运行完整精度和接口测试：

```bash
OPS_TILELANG_TEST_LEVEL=2 pytest tests/normalization/test_fused_dit_gate_residual_layernorm_scale_shift.py -m 'not benchmark'
```

测试以纯 PyTorch fp32 reference `tests/normalization/fused_dit_gate_residual_layernorm_scale_shift_ref.py` 为 oracle，按长尾精度标准逐元素比较两个输出，覆盖 `[1, 4096, 3072]` 与 `[2, 8192, 3072]` 两个典型 shape、`hidden` 为 64～7168 的分级 shape、奇数行数、带与不带 bias、大均值与大数值范围、`scale = -1` 和零方差行的精确期望、空输入、输入不被修改、注册算子直调与 `opcheck` 以及非法输入拒绝。

其中 `test_gate_residual_scale_shift_bf16`、`test_odd_num_rows`、`test_error_non_cuda` 和 `test_error_wrong_dtype` 移植自 FlashInfer 的 `tests/norm/test_fused_dit_layernorm.py`，沿用其 shape（`(1, 1920)`、`(1, 768)`、`(2, 1920)`、`(2, 768)`、`(4, 1920)`，`hidden = 3072`）、WAN 风格的 `temb` 输入和 PyTorch baseline。

图模式用例（`npugraph_ex`，`fullgraph=True`）覆盖：两级流水和单级流水两个分支各自的首次捕获、原存储刷新数据后重放、换同元信息新存储后重放；算子与上下游逐元素运算组合成一张图；空输入不回退 eager；通过 `set_num_ai_cores()` 或环境变量 `OPS_TILELANG_NUM_VECTOR_CORES`（配合 `clear_runtime_caches()`）改变核数后，同一个 compiled 对象重新捕获。

运行性能测试：

```bash
pytest tests/normalization/test_fused_dit_gate_residual_layernorm_scale_shift.py -m benchmark --run-benchmark
```

刷新显存画像和性能基线：

```bash
pytest tests/normalization/test_fused_dit_gate_residual_layernorm_scale_shift.py -m 'not benchmark' --refresh-mem
pytest tests/normalization/test_fused_dit_gate_residual_layernorm_scale_shift.py -m benchmark --run-benchmark --refresh-baseline
```

计时方式和基线生成方法见[测试说明](../../tests/README.md)。
