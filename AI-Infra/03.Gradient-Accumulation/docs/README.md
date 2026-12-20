# Gradient Accumulation | 梯度累积
中文 | [English](README.en.md)

<br>

## 1. 目录

```text
03.Gradient-Accumulation
├── main.py             # 拆分批次、累计梯度、更新权重
└── output              # 实验结果
```

[训练参数](../../configs.json)中，`batch_size` 是每次更新总共用多少条文本，`micro_batches` 是想尝试的单次处理量。

<br>

## 2. 为什么分四次算也能更新一次

假设每次更新想用 128 条文本，但显存一次只能处理 32 条。可以先让模型看 32 条，算出梯度，保留梯度并释放这批计算用到的中间结果。重复四次后，优化器才修改模型。

```text
第 1 批 32 条 → 反向传播 → 保留梯度
第 2 批 32 条 → 反向传播 → 加上新梯度
第 3 批 32 条 → 反向传播 → 加上新梯度
第 4 批 32 条 → 反向传播 → 加上新梯度 → AdamW 更新一次
```

设单次处理量为 $b$，累积次数为 $K$，有效批量为 $B$。当每份大小相同时，$B=bK$。例如 $32\times4=16\times8=128$。

<br>

## 3. 为什么不能直接把每份损失除以 4

[第一步训练](../../training.py)把 128 条文本拆成四份。每份都是 32 条，但文本长短不同，补齐位置的标签是 `-100`。真正需要预测的词元数量分别为 1,467、1,456、1,490、1,477，合计 5,890 个。

设 $S_i$ 是第 $i$ 份的有效词元交叉熵之和，$N$ 是整批的有效词元总数。$L$ 是平均损失，$\theta$ 是模型参数。对参数求梯度时，求和可以拆开。

$$
L=\frac{S_1+S_2+S_3+S_4}{5890},\qquad
\nabla_\theta L=\sum_{i=1}^{K}\nabla_\theta\left(\frac{S_i}{N}\right).
$$

如果四份各自算平均值再除以 4，短的那一份中每个词元的权重就偏大。[make_step](../main.py#L11) 先算整批的 `valid_tokens`，然后对每一份使用同一个分母。

```python
optimizer.zero_grad(set_to_none=True)
valid_tokens = (y != -100).sum()
for part_x, part_y in zip(x.split(micro_batch), y.split(micro_batch)):
    logits = model(part_x)
    loss_sum = F.cross_entropy(logits.flatten(0, 1), part_y.flatten(), reduction="sum")
    (loss_sum / valid_tokens).backward()
```

`part_x` 是一份输入，`part_y` 是对应的下一词目标。`reduction="sum"` 得到 $S_i$。每次 `backward()` 都往参数的 `.grad` 上累加。`optimizer.step()` 在循环外，只执行一次。若把清空梯度的代码移进循环，前几份的贡献就会丢失。[PyTorch 梯度累积说明](https://docs.pytorch.org/docs/2.11/notes/amp_examples.html#gradient-accumulation)

<br>

## 4. 运行

在仓库根目录使用装有 CUDA 版 PyTorch 的环境运行。

```bash
python AI-Infra/03.Gradient-Accumulation/main.py
```

[环境和指标说明](../../README.md) · [原始记录](../output/results.json)

<br>

## 5. RTX 5080 实测

4 层 Transformer 使用 FP32 和 AdamW，学习率 $0.001$。每组 6 次，每次预热 6 步、计时 32 步，均完成 38 次更新。表中每步时间包含该步的全部小批次。

| 每份条数 | 累积次数 | 每秒有效词元 | 每步毫秒（范围） | 峰值显存 | 验证损失 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 1 | 228,854 | 26.56（23.85–27.28） | 672.2 MiB | 0.726479 |
| 32 | 4 | 82,484 | 73.69（71.08–99.43） | 226.6 MiB | 0.726479 |
| 16 | 8 | 32,687 | 185.95（174.03–247.41） | 150.9 MiB | 0.726479 |

| 横轴表示每份文本条数，三组每次更新都看 128 条 |
| :---: |
| ![梯度累积的吞吐量、峰值显存和单次更新耗时](../output/comparison.png) |

每份 16 条时，首步梯度与整批计算的最大绝对差约为 $1.86\times10^{-8}$。峰值显存下降 77.6%，一次更新耗时约为原来的 7.0 倍。这里整批能够放进显存，直接用 128 条更快。
