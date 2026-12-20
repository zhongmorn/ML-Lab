# SDPA｜同一个注意力公式，两种算法实现
中文 | [English](README.en.md)

<br>

## 1. 目录

```text
08.SDPA
├── main.py             # 两种注意力、梯度检查和计时
├── configs.json        # 输入形状、预热和重复次数
├── plot.py             # 耗时和显存对比图
└── output              # 实验结果
```

<br>

## 2. 注意力要算出什么

读到一个字时，模型要判断前文哪些位置重要，再把那些位置的信息合起来。SDPA 是缩放点积注意力。它接收三组数，输出每个位置读到的上下文。

| 输入 | 白话理解 | [原模型](../../../Deep-Learning/04.Transformer/run/model.py)中的名字 |
| --- | --- | --- |
| $Q$，`q` | 这个位置想找什么 | `query` |
| $K$，`k` | 每个位置提供什么线索 | `key` |
| $V$，`v` | 找到后可以读到什么内容 | `value` |

每组输入和输出的形状都是 $B\times H\times T\times d$。这里每批 $B=8$ 条，$H=4$ 个头，每头 $d=64$ 维，序列长度 $T$ 取 64、256、1,024。用随机张量单独测注意力，原模型的文本窗口仍是 64。

<br>

## 3. 两种写法怎么算

### 3.1 逐步写出分数和权重

$$
S=\frac{QK^\top}{\sqrt d},\qquad
A=\operatorname{softmax}(S+M),\qquad O=AV.
$$

$S$ 是每对位置的匹配分数，$\top$ 交换最后两维。除以 $\sqrt d$ 控制分数的尺度。遮罩 $M$ 在未来位置取负无穷，在当前及过去的位置取 0。按行归一化得到权重 $A$，再用权重汇总内容，得到输出 $O$。

```python
scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
length = q.size(-2)
future = torch.ones(length, length, dtype=torch.bool, device=q.device).triu(1)
weights = scores.masked_fill(future, float("-inf")).softmax(dim=-1)
return weights @ v
```

[explicit](../main.py) 中的 `future` 只标记主对角线上方。举个例子，假设第二个位置给前三个位置打分为 $[0,0,9]$。第三个位置属于未来，遮住后变成 $[0,0,-\infty]$。权重就是 $[0.5,0.5,0]$。若三个内容分别为 $2,6,100$，输出是 $0.5\times2+0.5\times6=4$。未来的 100 不起作用。

<br>

### 3.2 交给 PyTorch 选择实现

```python
return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
```

`is_causal=True` 规定只能看当前位置及以前的内容。`dropout_p=0.0` 关闭随机丢弃。[PyTorch SDPA](https://docs.pytorch.org/docs/2.11/generated/torch.nn.functional.scaled_dot_product_attention.html) 会依据输入选择实现。`backend` 用 Profiler 记录调用，三种长度实际都走了 `aten::_scaled_dot_product_efficient_attention`。

为什么长文本容易占显存？显式写法中的 `scores` 有 $BHT^2$ 个元素，每个 BF16 元素占 2 字节。长度从 64 增至 1,024，单张分数表从 0.25 MiB 增至 64 MiB。还要存权重、输出和反向传播用的中间量。节省显存的实现可以分块处理，少保留整张表，位置之间的匹配关系依然要算。

<br>

## 4. 检查输出和反向传播

```python
output = attention(*inputs)
gradients = torch.autograd.grad(output, inputs, grad_outputs=upstream)
```

`inputs` 是 $Q,K,V$。`upstream` 模拟下一层传回的梯度，两种写法共用同一份。`forward_backward` 返回输出和三个输入梯度。`check_precision` 把相同的 BF16 输入转回 FP32，用显式写法算参照值。

$$
E(Z)=\frac{\lVert Z-Z_{\mathrm{ref}}\rVert_2}{\lVert Z_{\mathrm{ref}}\rVert_2}.
$$

$Z$ 依次取输出、查询梯度、键梯度、值梯度。$Z_{\mathrm{ref}}$ 是对应的 FP32 结果。$\lVert\cdot\rVert_2$ 表示把全部元素平方求和再开根号。`relative_l2` 记录四个相对误差，越小表示越接近参照。所有长度和两种写法中，最大相对误差约为 0.47%。

<br>

## 5. 运行

在仓库根目录使用装有 CUDA 版 PyTorch 的环境运行。

```bash
python AI-Infra/08.SDPA/main.py
```

[环境和指标说明](../../README.md) · [原始记录](../output/results.json)

<br>

## 6. RTX 5080 实测

固定种子 42。每种长度预热 10 次，交替先后顺序测 8 轮，每轮做 40 次前向和反向。表中时间取每轮平均耗时的中位数。额外峰值是张量峰值减去已在显存中的输入和上游梯度。加速比为显式耗时除以 SDPA 耗时。

| 长度 | 显式 ms | SDPA ms | 加速比 | 显式额外 MiB | SDPA 额外 MiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 0.939 | 0.285 | 3.29× | 1.50 | 1.77 |
| 256 | 0.906 | 0.360 | 2.52× | 18.06 | 7.06 |
| 1,024 | 4.139 | 0.818 | 5.06× | 265.00 | 28.26 |

| 左图是一次前向加反向的时间，右图是超出输入占用的峰值显存 |
| :---: |
| ![三种序列长度下显式注意力和 SDPA 的时间与显存](../output/comparison.png) |

长度 64 时，SDPA 更快，额外显存却从 1.50 增至 1.77 MiB。长度 1,024 时，额外显存下降 89.3%。这里没有算词嵌入、前馈层和优化器。[下一组实验](../../09.Training-Optimization/docs/README.md)把 SDPA 接回模型，测一次完整的训练更新。
