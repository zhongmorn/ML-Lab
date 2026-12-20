# 图像描述 | 逐词说出两个图形的位置关系
中文 | [English](README.en.md)

<br>

## 1. 目录

```text
05.Image-Captioning
├── main.py             # 运行实验，保存结果
├── requirements.txt    # Python 依赖
├── run
│   ├── configs.json    # 训练参数
│   ├── data.py         # 绘制图形并生成描述
│   ├── model.py        # 卷积图像编码器与 GRU 解码器
│   └── train.py        # 逐词训练，比较两种颜色搭配
├── tools
│   └── plot.py         # 验证曲线和同色场景预测
└── output              # 实验结果
```

<br>

## 2. 要学什么

给模型一张图，左边是红色圆形，右边是蓝色方块。模型从开始标记出发，一个词一个词地写出 `red circle left of blue square`。如果圆形在方块上方，句子就变成 `red circle above blue square`。

| 环节 | 输入 | 输出 |
| --- | --- | --- |
| 卷积编码器 | 一张 $3\times32\times32$ 的 RGB 图 | 128 维图像记忆 |
| GRU 解码器 | 上一步的记忆和上一个词 | 新记忆和下一个词的 13 个分数 |
| 生成 | 依次选取分数最高的词 | 5 或 6 个英文词，随后是结束标记 |

训练时如果两件物体总是不同颜色，模型还能正确描述两个同色物体吗？下面两组实验只改变训练时允许的颜色搭配。

<br>

## 3. 原理与代码

### 3.1 一张图怎样配一句话

[render](../run/data.py#L12) 随机画两个不重叠的图形。颜色有红、绿、蓝、黄，形状有圆形、正方形、三角形。大小、亮度和中心位置都有变化。横排先描述左边，竖排先描述上面。

[make_scenes](../run/data.py#L34) 用第一个颜色编号 $c_1$ 和偏移 $d$ 得到第二个编号 $c_2$。取余保证编号仍是 0 到 3。

$$
c_2=(c_1+d)\bmod 4.
$$

```python
first = torch.randint(4, (count,), generator=generator)
shift = torch.randint(*offsets, (count,), generator=generator)
colors = torch.stack((first, (first + shift) % 4), dim=1)
```

- `different_only` 取 $d\in\{1,2,3\}$，两种颜色一定不同。
- `all_colors` 取 $d\in\{0,1,2,3\}$。当 $d=0$ 时两种颜色相同。

<br>

### 3.2 图片怎样影响每一个词

[Captioner.forward](../run/model.py#L20) 先用两层卷积提取空间特征。每层步长都是 2，边长依次从 32 变成 16、8。展平后把 $24\times8\times8$ 个数映射成 128 维初始记忆。

```python
hidden = self.encoder(images).unsqueeze(0)
states, _ = self.gru(self.words(prefix), hidden)
return self.output(states)
```

$$
h_0=f(I),\qquad h_t=\operatorname{GRU}(E[w_{t-1}],h_{t-1}),\qquad
p_t=\operatorname{softmax}(Wh_t+b).
$$

| 符号 | 代码 | 作用 |
| --- | --- | --- |
| $I,f,h_0$ | `images`, `self.encoder`, `hidden` | 图片、编码器、初始记忆 |
| $w_{t-1},E$ | `prefix`, `self.words` | 第 $t$ 步输入的上一个词及其 32 维词向量表 |
| $h_t$ | `states` | GRU 将上一步记忆和词向量合成的新记忆 |
| $W,b,p_t$ | `self.output` 和交叉熵 | 输出层的权重、偏置和下一个词的概率分布 |

`unsqueeze(0)` 给单层 GRU 加上层数维度。词表的 13 项包括 4 种颜色、3 种形状、`left`、`of`、`above` 以及 3 个控制标记。

<br>

### 3.3 为什么训练时要错开一个词

[train_model](../run/train.py#L22) 训练时提供正确的上一个词，这叫教师强制。`<bos>` 表示开始，`<eos>` 表示结束，`<pad>` 将短句补齐。

| 序列 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 输入 | `<bos>` | red | circle | above | blue | square | `<eos>` |
| 目标 | red | circle | above | blue | square | `<eos>` | `<pad>` |

```python
logits = model(images, captions[:, :-1])
targets = captions[:, 1:]
loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=PAD)
```

$$
L=-\frac{1}{\lvert A\rvert}\sum_{(i,t)\in A}\log p_{i,t}(w_{i,t}).
$$

$A$ 是这一批中目标不是 `<pad>` 的位置集合，$\lvert A\rvert$ 是有效词元数。$p_{i,t}(w_{i,t})$ 是模型给第 $i$ 张图第 $t$ 个正确词的概率。短句有 6 个有效位置，长句有 7 个，结束标记也要学。

<br>

### 3.4 预测时从哪里得到下一个输入

[generate](../run/model.py#L26) 只接收图片。先送入 `<bos>`，以后把自己刚选出的词送回 GRU。每句最多走七步。生成 `<eos>` 后，这一句剩余的位置都填 `<pad>`。

```python
state, hidden = self.gru(self.words(token), hidden)
token = self.output(state).argmax(dim=-1)
token = token.masked_fill(finished, PAD)
finished |= token == EOS
```

例如模型生成 `left` 后，下一步还要生成 `of`。生成 `above` 后，下一步就该给出第二个物体的颜色。

<br>

## 4. 实验结果

[配置](../run/configs.json) 为 CPU、种子 42、Adam、学习率 $0.002$、每批 128 张。两组初始权重相同，各训练 12 轮，每轮生成 6,400 张图。验证集固定 800 张异色图。两组共用相同的 3,000 张测试图。

| 训练搭配 | 测试搭配 | 关系词正确 | 整句答对 | 整句准确率 |
| --- | --- | ---: | ---: | ---: |
| 只见异色 | 异色 | 100.00% | 1,500/1,500 | 100.00% |
| 只见异色 | 同色 | 100.00% | 1,494/1,500 | **99.60%** |
| 允许同色 | 异色 | 100.00% | 1,500/1,500 | 100.00% |
| 允许同色 | 同色 | 100.00% | 1,500/1,500 | **100.00%** |

| 左图为验证集整句准确率，右图每种颜色各取一张同色测试图，优先展示第一组的错例。 |
| :---: |
| ![两种训练搭配下的图形描述和生成错误](../output/training.png) |

[评估](../run/train.py#L9) 检查每个预测词和结束位置。第一组把右侧的红方块说成了红圆形，也把下方的蓝方块说成了绿方块。两组在同色图上相差 6 句。场景只有两种句式和三种形状，分数只反映这些规则内的表现。[逐轮结果与样例](../output/results.json)

<br>

## 5. 运行实验

从仓库根目录运行。程序直接生成图片和目标句，无需额外数据集。

```bash
cd Multimodal-Learning/05.Image-Captioning
python -m pip install -r requirements.txt
python main.py
```

如果电脑上已有安装好依赖的 `RL` 环境，进入实验目录后直接运行 `conda run -n RL python main.py`。
