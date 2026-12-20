# 交叉注意力 | 在九宫格里找数字
中文 | [English](README.en.md)

<br>

## 1. 目录

```text
04.Cross-Attention
├── main.py             # 运行实验，保存结果
├── requirements.txt    # Python 依赖
├── run
│   ├── configs.json    # 训练参数
│   ├── data.py         # 划分手写图，组装九宫格
│   ├── model.py        # 方向词查询、位置编码与数字分类
│   └── train.py        # 保留右下角问题，测试定位与识别
├── tools
│   └── plot.py         # 九宫格、注意力热图与测试对照
└── output              # 实验结果
```

<br>

## 2. 要学什么

看到一张九宫格，问 `bottom right`，模型要先找到右下角，再读出那一格的数字。第一张测试图的最后一行是 4、5、6，所以答案是 6。

| 输入 | 模型做什么 | 输出 |
| --- | --- | --- |
| 9 张 $8\times8$ 的手写数字图 | 每张图编码一次 | 9 个图像向量 |
| 行词、列词各一个 | 计算每一格和问题的匹配程度 | 9 个和为 1 的注意力权重 |
| 加权后的图像特征 | 判断数字 | 0 到 9 的分类分数 |

训练时会问 `bottom left`、`top right` 等八个位置，唯独不问 `bottom right`。右下角的图片一直可见。测试考查的是模型能否重组两个见过的方向词。

<br>

## 3. 原理与代码

### 3.1 先分原图，再组九宫格

[load_data](../run/data.py#L12) 使用 [scikit-learn Digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) 的 1,797 张手写图。按数字分层，训练、验证、测试各用 1,257、180、360 张。像素值除以 16，缩放到 0 至 1。

[make_grids](../run/data.py#L25) 为每格独立抽一个数字，再从该数字的图片池抽一张图。数字可以重复。同一张原图可在本组数据中反复使用，三个集合之间不共享原图。

<br>

### 3.2 问题和图像怎样配对

[GridReader.forward](../run/model.py#L24) 从文字得到查询，从图像和位置得到键，从图像得到值。这种用一种输入去选择另一种输入的信息的做法，叫交叉注意力。

```python
rows, cols = words.T
queries = torch.cat((self.row_word(rows), self.col_word(cols)), dim=1)
values = self.visual(images)
keys = self.key(values)
if use_position:
    r, c = QUESTIONS.T
    keys = keys + torch.cat((self.row_pos(r), self.col_pos(c)), dim=1)
```

$$
q=[E_r(u);E_c(v)],\quad v_j=f(x_j),\quad
k_j=W_k v_j+b_k+[P_r(r_j);P_c(c_j)].
$$

| 符号 | 代码 | 含义 |
| --- | --- | --- |
| $q$ | `queries` | 行词 $u$ 和列词 $v$ 分别查词表 $E_r,E_c$，拼成 32 维查询 |
| $v_j$ | `values` | 编码器 $f$ 将第 $j$ 张图 $x_j$ 变成 96 维的值 |
| $k_j$ | `keys` | `self.key` 的权重 $W_k$ 和偏置 $b_k$ 投影图像，再加上该格行列编号 $r_j,c_j$ 对应的位置向量 $P_r,P_c$ |

方括号中的分号表示拼接。问题按从左到右、从上到下排列。`bottom right` 的行列编号是 `[2, 2]`，对应最后一格。

<br>

### 3.3 从权重到答案

```python
scores = queries @ keys.transpose(1, 2) / math.sqrt(keys.size(-1))
attention = scores.softmax(dim=-1)
context = attention @ values
return self.classifier(context), attention
```

$$
s_j=\frac{q^\top k_j}{\sqrt{32}},\qquad
a_j=\frac{\exp(s_j)}{\sum_{m=1}^{9}\exp(s_m)},\qquad
z=\sum_{j=1}^{9}a_jv_j.
$$

$s_j$ 是匹配分数，除以键维度的平方根来控制量级。`softmax` 在九格中分配权重 $a_j$，$m$ 遍历所有格子。$z$ 是 `context`，保留加权后的图像内容。最后分类器对 10 个数字打分。

第一张测试图里，问右下角时，右下角占 72.87% 的权重，右上角占 11.41%。模型最后答 6。权重表示从哪一格取了多少信息，分类器输出 10 个分数，对这些分数做 softmax 才得到各数字的概率。

<br>

### 3.4 怎样让模型自己学会定位

[训练循环](../run/train.py#L32) 每次只取前八个问题和答案。每组保留全部九张图。

```python
words = QUESTIONS[:-1]
logits, _ = model(images[ids], words)
targets = labels[ids, :-1]
loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
```

$$
L=-\frac{1}{8B}\sum_{n=1}^{8B}\log p_{n,y_n}.
$$

$B$ 是一批九宫格的数量，$y_n$ 是第 $n$ 道题的正确数字，$p_{n,y_n}$ 是模型给它的概率。交叉熵 $L$ 只检查数字答案。误差通过 `context` 传到方向词、位置向量和图像编码器。

<br>

## 4. 实验结果

[配置](../run/configs.json) 为 CPU、种子 42、Adam、学习率 $0.003$、每批 128 组，训练 15 轮。每轮重新组装 2,400 组，验证固定 300 组，测试固定 1,000 组。

| [测试方式](../run/train.py#L13) | 答对数 | 准确率 |
| --- | ---: | ---: |
| 训练问过的八个位置 | 7,636/8,000 | 95.45% |
| 没问过的右下角 | 950/1,000 | **95.00%** |
| 全部问题 | 8,586/9,000 | **95.40%** |
| 去掉位置向量 | 1,737/9,000 | 19.30% |
| 问题循环错移一位，保留原答案 | 958/9,000 | 10.64% |

| 第一组测试数字、右下角的注意力权重和分类准确率 |
| :---: |
| ![手写数字九宫格和注意力分布](../output/training.png) |

9,000 道题里，权重最大的格子有 100% 符合问题，但仍有 414 道数字读错。比如第一组的上中格实际是 1，模型读成了 4。[预测和权重](../output/results.json)

<br>

## 5. 运行实验

从仓库根目录运行。手写数字随 scikit-learn 安装，无需另下数据。

```bash
cd Multimodal-Learning/04.Cross-Attention
python -m pip install -r requirements.txt
python main.py
```

如果电脑上已有安装好依赖的 `RL` 环境，进入实验目录后直接运行 `conda run -n RL python main.py`。
