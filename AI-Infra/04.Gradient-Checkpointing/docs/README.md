# Gradient Checkpointing | 激活重计算
中文 | [English](README.en.md)

<br>

## 1. 目录

```text
04.Gradient-Checkpointing
├── main.py             # 普通训练与逐块重算对照
└── output              # 实验结果
```

[训练参数](../../configs.json)和[数据划分](../../training.py)与 02、03 相同。这里固定每批 128 条，只切换是否重算中间结果。

<br>

## 2. 反向传播为什么需要额外显存

一条文本经过 Transformer，每层都会算出注意力权重、前馈网络输出等中间结果，通常叫作激活值。训练时，反向传播需要其中一些值来求梯度。

以简单的乘法 $y=wx$ 为例，$x$ 是输入，$w$ 是权重，$L$ 是最后的损失。求 $w$ 的梯度就要用到前向传播时的 $x$。

$$
\frac{\partial L}{\partial w}=\frac{\partial L}{\partial y}\,x.
$$

如果 $x$ 自己也是前一步算出的中间值，就可以选择保留它，或者保留更早的输入，在需要时重新计算 $x$。这里的 checkpoint 指留在内存中的计算起点。整个过程不写模型存档。

<br>

## 3. 一个计算块怎么重算

令 $h_0$ 为词向量加位置编码，$F_i$ 为第 $i$ 个 Transformer 块，$h_i$ 为该块输出。`hidden` 保存当前这一步的结果。

$$
h_i=F_i(h_{i-1}),\qquad i=1,2,3,4.
$$

[make_step](../main.py#L12) 在每个块外加一层开关。普通路径直接运行 `block(hidden)`。开启时，PyTorch 保留块的输入，并在反向传播时重新执行所需的计算。

```python
hidden = model.embed(x)
for block in model.block:
    if recompute:
        hidden = checkpoint(block, hidden, use_reentrant=False)
    else:
        hidden = block(hidden)
```

假设需要第 3 层的某个中间结果，程序就从保存的 $h_2$ 开始，重算第 3 层所需的部分。`use_reentrant=False` 允许拿到所需值后提前停止重算。[PyTorch checkpoint 说明](https://docs.pytorch.org/docs/2.11/checkpoint.html)

```python
logits = model.lm_head(model.output_norm(hidden))
loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
loss.backward()
optimizer.step()
```

`logits` 是下一词分数，`y` 是正确编号。`loss.backward()` 触发重算，`optimizer.step()` 仍只执行一次。与[梯度累积](../../03.Gradient-Accumulation/docs/README.md)的区别在于，这里一次就处理完整的 128 条文本。

<br>

## 4. 运行

在仓库根目录使用装有 CUDA 版 PyTorch 的环境运行。

```bash
python AI-Infra/04.Gradient-Checkpointing/main.py
```

[环境和指标说明](../../README.md) · [原始记录](../output/results.json)

<br>

## 5. RTX 5080 实测

4 层 Transformer 使用 FP32 和 AdamW，学习率 $0.001$。每种方式重复 6 次，每次预热 6 步、计时 32 步。比较第 38 次更新后的验证损失。

| 方式 | 每秒有效词元 | 每步毫秒（范围） | 峰值显存 | 验证损失 |
| --- | ---: | ---: | ---: | ---: |
| 普通训练 | 247,671 | 24.54（21.92–26.97） | 681.2 MiB | 0.726479 |
| 逐块重算 | 212,709 | 28.58（25.16–34.08） | 281.8 MiB | 0.726479 |

| 每批仍为 128 条，重算减少了峰值显存，也增加了计算时间 |
| :---: |
| ![普通训练和激活重计算的吞吐量、显存与时间](../output/comparison.png) |

两组首步梯度的最大绝对差为 0。重算将峰值显存降低 **58.6%**，每步多用约 **4.03 毫秒**。如果批量已合适，但中间激活占用过大，可以优先试这种做法。
