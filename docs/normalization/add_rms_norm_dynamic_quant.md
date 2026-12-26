# AddRmsNormDynamicQuant

对两个输入逐元素相加，沿最后一维做 RMSNorm，乘以 `gamma` 后按行动态量化为 int8。归一化使用 FP32 残差和，返回的残差和转换为输入 dtype。

```text
s = fp32(x1) + fp32(x2)
v = s * rsqrt(mean(s², dim=-1, keepdim=True) + epsilon) * fp32(gamma)
scale = max(amax(abs(v), dim=-1), 1e-12) / 127
```

## 接口

```python
add_rms_norm_dynamic_quant(x1, x2, gamma, epsilon=1e-6)
```

| 参数 | 要求 |
| --- | --- |
| `x1`、`x2` | 同形、同 dtype 的连续 NPU 张量，形状为 `(..., N)`，支持 FP16、BF16 |
| `gamma` | 形状为 `(N,)`，dtype 与输入相同 |
| `epsilon` | 有限正数，默认 `1e-6` |

内核最多处理两个 8192 元素分块。支持 `1 ≤ N ≤ 16384`，行宽超界时抛出 `ValueError`。

调用方须确保所有 NPU 输入张量均位于当前使用的同一张 NPU 上，不支持跨卡混用。

所有 NPU 输入张量均须采用 ND 格式并在内存中连续。算子不检查或转换存储格式，不支持 NZ 格式。若上游产生了 `FRACTAL_NZ` 等非 ND 格式的张量，调用方需在调用算子前使用 `x = torch_npu.npu_format_cast(x, torch_npu.Format.ND)` 将其转换为 ND 格式。

## 输出

返回 `(y, x_out, scale_out)`。量化结果 `y` 为 int8，残差和 `x_out` 与输入 dtype 相同，两者均与输入同形。`scale_out` 为 FP32，形状为 `x1.shape[:-1]`。行数为零时返回对应形状的空张量。 接口在当前 NPU 上分配输出，不接受 `out=`。

## 调用示例

```python
import torch
import torch_npu

from cann_ops_tilelang import add_rms_norm_dynamic_quant

x = torch.randn(8, 128, device='npu', dtype=torch.float16)
residual = torch.randn_like(x)
gamma = torch.ones(128, device='npu', dtype=x.dtype)
y, x_out, scale_out = add_rms_norm_dynamic_quant(x, residual, gamma)
```

## torch.compile 入图

使用上例的输入，在固定形状下通过 `npugraph_ex` 执行前向推理。需要保留多轮结果时，请在下次调用前复制输出。

```python
with torch.inference_mode():
    compiled = torch.compile(add_rms_norm_dynamic_quant, backend='npugraph_ex', fullgraph=True, dynamic=False)
    result = compiled(x, residual, gamma)
```

以下用例验证算子注册、空输入、ACL Graph 捕获与重放，并对照 PyTorch 参考结果检查原地更新输入和更换输入存储后的输出。

```bash
pytest tests/normalization/test_add_rms_norm_dynamic_quant.py -k 'compile or graph_contract'
```

## 测试

精度测试对照 PyTorch 参考实现，检查量化结果、残差和与逐行 scale。`test_add_rms_norm_dynamic_quant_width_limit` 验证行宽 16384 时的三个输出，以及行宽 16385 时的异常。

验证环境为 Ascend950PR_9599、CANN 9.3.0、PyTorch 2.10.0+cpu、torch_npu 2.10.0 和 TileLang 0.1.15+cpu.git194c1b89。

在仓库根目录运行正确性与接口测试。

```bash
pytest tests/normalization/test_add_rms_norm_dynamic_quant.py -m 'not benchmark'
```

性能回归使用 msprof（warmup=0、rep=30），相对阈值为 10%，绝对阈值为 1 µs。

```bash
pytest tests/normalization/test_add_rms_norm_dynamic_quant.py -m benchmark --run-benchmark \
    --benchmark-regression-threshold=0.10 --benchmark-min-delta-us=1.0
```

刷新当前测试用例的显存画像和 A5 性能基线。

```bash
pytest tests/normalization/test_add_rms_norm_dynamic_quant.py -m 'not benchmark' --refresh-mem
pytest tests/normalization/test_add_rms_norm_dynamic_quant.py -m benchmark --run-benchmark --refresh-baseline
```

[测试说明](../../tests/README.md)
