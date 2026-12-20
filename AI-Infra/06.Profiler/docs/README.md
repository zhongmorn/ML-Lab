# PyTorch Profiler｜训练时间花在哪里
中文 | [English](README.en.md)

<br>

## 1. 目录

```text
06.Profiler
├── main.py             # 训练分段计时、算子分析和绘图
└── output              # 实验结果
```

<br>

## 2. 把一步训练拆开看

`Profiler` 像一张耗时清单。先看模型在哪个阶段花时间，再看具体是哪一行计算占得多。这里给 [原来的 Transformer](../../../Deep-Learning/04.Transformer/run/model.py) 输入 128 条文本，每条占 64 个位置，让它预测下一个词元。

| [update](../main.py) 中的代码 | 做什么 | 交给下一步的结果 |
| --- | --- | --- |
| `optimizer.zero_grad(set_to_none=True)`、`model(x)`、`F.cross_entropy(...)` | 清旧梯度，预测下一个词，和正确答案比较 | 每个位置的分数 `logits` 和一个损失 `loss` |
| `loss.backward()` | 沿模型往回算，求每个参数对损失的影响 | 参数的 `.grad` |
| `optimizer.step()` | AdamW 用梯度调整参数 | 下一批会用到的新权重 |

[stage_times](../main.py) 在同一条 GPU 执行队列中插入四个 [CUDA 事件](https://docs.pytorch.org/docs/2.11/generated/torch.cuda.Event.html)。`marks[0]` 是开始，`marks[1]` 到 `marks[3]` 分别标记上表三段的结束。等 GPU 完成后，`row[i].elapsed_time(row[i + 1])` 读取相邻标记的毫秒差。

$$
t_i=e_{i+1}-e_i,\qquad p_i=\frac{\bar t_i}{\bar t_0+\bar t_1+\bar t_2}.
$$

$e_i$ 是第 $i$ 个标记的时间，$i=0,1,2$ 对应三段。$\bar t_i$ 是多步平均耗时，`stages` 里的 `share_pct` 等于 $100p_i$。时间里也可能包含等待 CPU 提交任务的空隙。

<br>

## 3. 从算子找到模型代码

算子就是一次具体计算，比如矩阵乘法。`top_operators` 单独再跑 4 步，打开 [PyTorch Profiler](https://docs.pytorch.org/docs/2.11/profiler.html) 的 `record_shapes=True`，记录每个算子收到的张量形状。采集形状会增加开销，所以这 4 步只用来定位计算。

以 [TransformerBlock.ffn](../../../Deep-Learning/04.Transformer/run/model.py) 里的 `nn.Linear(width, 4 * width)` 为例。128 条文本各有 64 个位置，展平得到 $128\times64=8192$ 行。每行的特征从 256 维扩成 1,024 维。

$$
Y=XW^\top+b,\qquad
\frac{\partial \mathcal L}{\partial X}=GW,\qquad
\frac{\partial \mathcal L}{\partial W}=G^\top X.
$$

$X$ 是输入，$W$ 是 `Linear.weight`，$b$ 是 `Linear.bias`，$Y$ 是输出。$\mathcal L$ 是损失，$G=\partial\mathcal L/\partial Y$ 是后面一层传回来的梯度，$\top$ 表示交换矩阵的行和列。前向做一次带偏置的乘法，反向通常还要分别求输入和权重的梯度。

| 实测算子 | 占比 | 怎么读 |
| --- | ---: | --- |
| `aten::mm` | 41.1% | 矩阵乘法。反向计算输入和权重的梯度会调用它 |
| `aten::addmm` | 30.8% | 矩阵相乘再加偏置。最耗时的一组输入中有 $8192\times256$ 和 $256\times1024$ |
| `aten::bmm` | 4.1% | 批量矩阵乘法。注意力把 128 条文本的 4 个头看成 512 组矩阵 |

这里的占比分母是全部 `aten::` 算子的 `self_device_time_total` 之和。只算直接归到该算子的 GPU 时间，避免把子调用再加一遍。一个算子可以被多层调用，`mm` 和 `addmm` 合计 71.9% 不能全部算给某一层。

<br>

## 4. 运行

在仓库根目录使用装有 CUDA 版 PyTorch 的环境运行。

```bash
python AI-Infra/06.Profiler/main.py
```

[环境和指标说明](../../README.md) · [原始记录](../output/results.json)

<br>

## 5. RTX 5080 实测

[公共配置](../../configs.json)使用 4 层、宽度 256、4 头、FP32 和 AdamW。每轮预热 6 步，记录 32 步，重复 6 轮。下表是 192 步的平均值。第 38 步的验证损失为 0.726479。

| 训练阶段 | 毫秒/步 | 阶段占比 |
| --- | ---: | ---: |
| 前向和损失 | 6.12 | 34.0% |
| 反向传播 | 11.53 | 64.0% |
| AdamW 更新 | 0.37 | 2.0% |

| 左图看训练阶段，右图看算子。两张图的百分比分别计算 |
| :---: |
| ![训练一步的阶段耗时和前八个算子的 GPU 时间占比](../output/comparison.png) |

一步约 18.02 毫秒。即使把 AdamW 这段耗时减半，每步也只省约 0.18 毫秒。更值得先试的是[减少重复的计算层](../../07.Transformer-Scaling/docs/README.md)，或[用较低精度做矩阵乘法](../../02.Mixed-Precision/docs/README.md)，再看验证损失有没有变差。
