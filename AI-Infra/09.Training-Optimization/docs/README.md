# Transformer｜把优化放回完整训练
中文 | [English](README.en.md)

<br>

## 1. 目录

```text
09.Training-Optimization
├── main.py             # 组合混合精度与注意力实现
├── configs.json        # 层数、总步数、重复次数
└── output              # 实验结果
```

<br>

## 2. 要解决什么问题

[结构对照](../../07.Transformer-Scaling/docs/README.md)中，2 层模型训练快，验证损失也接近 4 层基线。现在固定这个 2 层模型，比较两项工程改动。输入仍是一批 128 条、每条 64 个位置的文本窗口。输出仍是每个位置的 324 个下一词元分数。

[main.py](../main.py) 中的 `modes` 存放两个开关。`make_step` 通过 `use_bf16, use_sdpa = option` 读出它们。

| 组别 | `use_bf16` | `use_sdpa` | 想知道什么 |
| --- | --- | --- | --- |
| FP32 | `False` | `False` | 原始实现要多久 |
| FP32+SDPA | `False` | `True` | 只换注意力会怎样 |
| BF16 | `True` | `False` | 只换计算精度会怎样 |
| BF16+SDPA | `True` | `True` | 两种改动放在一起会怎样 |

<br>

## 3. 代码改在哪里

### 3.1 保留学到的权重，换掉注意力计算

```python
self.qkv = original.qkv
self.projection = original.projection
```

`SDPAAttention` 直接沿用原来的输入和输出投影，优化器仍指向这些参数。`qkv` 把每个位置的 256 维特征变成三组 256 维特征。每组再拆成 4 个头，每头 64 维。

```python
q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
context = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
return self.projection(context.transpose(1, 2).reshape(batch, length, width))
```

`q`、`k`、`v` 分别是查询、键和值，形状均为 $128\times4\times64\times64$。`context` 只汇总当前及以前的位置。合并头后恢复为 $128\times64\times256$。[注意力公式和算例](../../08.SDPA/docs/README.md)解释了中间这一步。

<br>

### 3.2 让适合的运算使用 BF16

```python
with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
    logits = model(x)
    loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
loss.backward()
optimizer.step()
```

`autocast` 让一部分运算用 BF16，模型参数仍是 FP32。`backward()` 和 `optimizer.step()` 放在作用域外。所有组都用 [training.py](../../training.py) 的 `validation_loss` 以 FP32 验证，避免评估精度不同影响对比。

<br>

## 4. 运行

在仓库根目录使用装有 CUDA 版 PyTorch 的环境运行。

```bash
python AI-Infra/09.Training-Optimization/main.py
```

[环境和指标说明](../../README.md) · [原始记录](../output/results.json)

[本地配置](../configs.json)覆盖[公共配置](../../configs.json)中的层数和重复次数，并用 `total_steps` 减去预热步数得到 `timed_steps`。想看更深的模型，可只把本地 `layers` 从 2 改到 4，再跑相同四组。

<br>

## 5. RTX 5080 首测

2 层、宽度 256、4 头，共 1,746,244 个参数。固定种子 42，使用相同的 1,920 条训练文本和 128 条验证文本，AdamW 学习率 $0.001$。每组更新 160 步，前 6 步预热，后 154 步处理 935,045 个有效词元。各组轮换次序重复 8 次。

| 组别 | 有效词元/秒 | 毫秒/步（范围） | 峰值 MiB | 验证损失 |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 709,154 | 8.56 (5.72–12.55) | 397.1 | 0.289549 |
| FP32+SDPA | 744,228 | 8.16 (5.06–12.49) | 381.4 | 0.289549 |
| BF16 | 740,339 | 8.20 (6.75–8.81) | 296.0 | 0.289462 |
| BF16+SDPA | 932,261 | 6.51 (5.33–7.06) | 271.3 | 0.289301 |

| 左起为完整训练的吞吐量、峰值显存、每步时间 |
| :---: |
| ![两层 Transformer 的四组精度和注意力对照](../output/comparison.png) |

耗时取中位数，显存取最大峰值。验证损失来自各组第一次训练后的评估。8 次重复用于测速度，使用的初始权重和批次都相同。

$$
g_R=\frac{R_1}{R_0}-1,\qquad
s_M=1-\frac{M_1}{M_0}.
$$

吞吐提升比例 $g_R$ 和显存节省比例 $s_M$ 用两个指标计算。$R$ 是 `tokens_per_s`，$M$ 是 `peak_mib`。下标 0 表示 FP32 基线，1 表示 BF16+SDPA。把表中数字代入，吞吐量提高 **31.5%**，峰值显存减少 **31.7%**，每步时间缩短 **23.9%**。四组验证损失的差距小于 0.0003。

只看 SDPA 的作用，要保持精度相同。BF16 下加 SDPA，完整训练吞吐量增加 **25.9%**。前馈网络、梯度和优化器仍要花时间。[单独测注意力](../../08.SDPA/docs/README.md)的批量也更小，不能把局部的加速倍数直接套给整步训练。

<br>

## 6. 为什么还要复测

在同一张 5080 上重新启动程序，数据、代码和参数保持一致。下面比较两次完整运行的中位吞吐量。每次各有 8 轮计时。复测记录在 [results.json](../output/results.json) 的 `replication` 中。

| 组别 | 首测有效词元/秒 | 复测有效词元/秒 | 两次峰值 MiB |
| --- | ---: | ---: | ---: |
| FP32 | 709,154 | 815,746 | 397.1 |
| FP32+SDPA | 744,228 | 924,399 | 381.4 |
| BF16 | 740,339 | 676,146 | 296.0 |
| BF16+SDPA | 932,261 | 839,833 | 271.3 |

- **固定精度再看 SDPA。** FP32 下，两次吞吐量分别提高 4.9% 和 13.3%。BF16 下分别提高 25.9% 和 24.2%，两次共 16 轮都比同轮单用 BF16 更快。
- **同时换精度和注意力。** BF16+SDPA 相对 FP32 的优势从 31.5% 变成 3.0%。复测最快的是 FP32+SDPA。后台负载和短测波动都会影响计时，单次排名不能保证下次照旧。
- **显存和损失。** 四组各自的峰值和最终损失在复测时都保持一致。显存紧张时先试 BF16+SDPA。追求速度时，把 FP32+SDPA 也放进对照。
