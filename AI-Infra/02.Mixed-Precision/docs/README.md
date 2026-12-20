# Mixed Precision | 混合精度训练
中文 | [English](README.en.md)

<br>

## 1. 目录

```text
02.Mixed-Precision
├── main.py             # 自动混合精度与损失缩放
└── output              # 实验结果
```

[训练参数](../../configs.json)和[训练循环](../../training.py)由 02–04 共用。这里只改变计算用的数字格式。

<br>

## 2. 哪些数字可以少占显存

输入是 128 条文本窗口，模型预测每个位置的下一个词元。`logits` 保存各位置的 324 个候选分数，`y` 是正确的词元编号。三组都用相同数据和 AdamW 更新权重。

| 格式 | 每个数 | 特点 |
| --- | ---: | --- |
| FP32 | 4 字节 | 作为精度基线 |
| FP16 | 2 字节 | 能表示的数值范围较窄，很小的梯度容易舍入到零 |
| BF16 | 2 字节 | 指数位数与 FP32 相同，表示范围大，有效数字较少 |

以一个形状为 $128\times64\times256$ 的隐藏张量为例。三个数依次表示批量、序列长度和每个词元的特征维度。设每个数占 $b$ 字节，张量大小为

$$
M=\frac{128\times64\times256\times b}{2^{20}}\ \mathrm{MiB}.
$$

FP32 需要 8 MiB，16 位需要 4 MiB。权重、优化器状态和部分中间计算仍保留 FP32，所以整个训练过程的显存不会直接减半。

<br>

## 3. 代码怎样切换精度

### 第一步，按算子选择精度

[make_step](../main.py#L12) 中的 `dtype` 指定本组精度。`autocast` 让适合低精度的矩阵乘法使用 FP16 或 BF16，在这里交叉熵仍用 FP32 计算。`flatten` 将批次和序列位置合并，让每行分数对应一个目标。

```python
with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
    logits = model(x)
    loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
```

<br>

### 第二步，防止 FP16 的小梯度变成零

损失 $L$ 描述模型预测错了多少。$\theta$ 是网络参数，$\nabla_\theta L$ 是告诉优化器如何调整参数的梯度。先将损失乘以缩放倍数 $S$，反向传播后再除以 $S$。

$$
L'=SL,\qquad g'=\nabla_\theta L'=S\nabla_\theta L,\qquad g=\frac{g'}{S}.
$$

例如一个梯度是 $10^{-8}$，放大 1,024 倍后约为 $1.024\times10^{-5}$，更容易用 FP16 表示。`scaler` 的初始倍率是 1,024，仅在 FP16 组启用。

```python
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

第一行放大损失并反向传播。第二行还原梯度并检查数值，若出现无穷大或无效值就跳过这次更新。第三行调整倍率。程序核对每次训练是否完成全部 38 次更新。[PyTorch 混合精度说明](https://docs.pytorch.org/docs/2.11/amp.html)

<br>

## 4. 运行

在仓库根目录使用装有 CUDA 版 PyTorch 的环境运行。

```bash
python AI-Infra/02.Mixed-Precision/main.py
```

[环境和指标说明](../../README.md) · [原始记录](../output/results.json)

<br>

## 5. RTX 5080 实测

4 层 Transformer，宽度 256，4 个注意力头。AdamW 学习率 $0.001$。每次预热 6 步、计时 32 步，重复 6 次。每步耗时列给出中位数和最小到最大值。验证损失在第 38 步后用 FP32 测量。

| 精度 | 每秒有效词元 | 每步毫秒（范围） | 峰值显存 | 验证损失 |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 264,019 | 23.02（20.46–24.79） | 672.2 MiB | 0.726479 |
| FP16 | 217,377 | 27.96（26.44–29.92） | 469.2 MiB | 0.726485 |
| BF16 | 257,175 | 23.63（21.81–25.65） | 469.2 MiB | 0.726282 |

| 三种精度的吞吐量、峰值张量显存和每步耗时 |
| :---: |
| ![FP32、FP16 与 BF16 单卡训练对比](../output/comparison.png) |

BF16 节省了 30.2% 的峰值显存。这次它的吞吐量比 FP32 低 2.6%，两组耗时范围有重叠。训练 38 步后，三组验证损失接近。
