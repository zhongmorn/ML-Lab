# Feature Fusion | Fashion-MNIST 特征融合
中文 | [English](README.en.md)

<br>

## 1. 目录

```text
01.Feature-Fusion
├── main.py              # 运行实验、保存结果
├── requirements.txt     # Python 依赖
├── run
│   ├── configs.json     # 数据划分、训练参数和像素阈值
│   ├── data.py          # 提取轮廓属性、遮挡图像
│   ├── model.py         # 编码、特征拼接和分类
│   └── train.py         # 训练、评估和打乱属性对照
├── tools
│   └── plot.py          # 准确率曲线和预测样例
└── output               # 实验结果
```

<br>

## 2. 半张图加三个属性，能认出衣服吗？

只看上半张图，模型把测试集里编号 `10` 的外套认成了套头衫。再提供下半图的三个轮廓属性，融合模型把它认成了外套。下面从这张图开始，看看两路信息怎样一起参与判断。

| 种子 42 的四个样例。Original 是原图，Visible 是融合模型看到的图。绿色表示答对，红色表示答错。 |
| :---: |
| ![上半图模型与融合模型在改对、改错、都对和都错四种情况下的预测](../output/examples.png) |

[Fashion-MNIST](https://arxiv.org/abs/1708.07747) 提供灰度图和类别。这里用同一张图的两部分模拟「图像＋结构化属性」。属性只从下半图像素计算，提取过程不读取类别。实际使用时，只有上半图还不够，还需要另外提供这三个属性。

<br>

## 3. 从输入到预测

### 3.1 下半图怎样变成三个编号

[lower_coverage](../run/data.py#L14) 先取归一化到 $[0,1]$ 的图像。把亮度达到 $0.2$ 的像素当作前景，统计它在三个区域中所占的比例。行列下标从 0 开始。

```python
lower = (images[:, 14:] >= threshold).float()
overall = lower.mean(dim=(1, 2))
center = lower[:, :, 12:16].mean(dim=(1, 2))
bottom = lower[:, 7:].mean(dim=(1, 2))
```

| 属性 | 原图区域 | 编号 10 的前景占比 | 档位 |
| --- | --- | ---: | --- |
| `overall` | 下半图，行 14–27 | $205/392\approx52.3\%$ | 中 |
| `center` | 下半图的中间四列，列 12–15 | $32/56\approx57.1\%$ | 中 |
| `bottom` | 最下面七行，行 21–27 | $63/196\approx32.1\%$ | 低 |

[encode](../run/data.py#L23) 把每个占比 $r$ 转为编号 $a$。符号 $\mathbf{1}[\cdot]$ 表示条件成立时加 1，否则加 0。

$$
a=1+\mathbf{1}[r\geq 1/3]+\mathbf{1}[r\geq 2/3].
$$

```python
attributes = 1 + (ratios >= 1 / 3).long() + (ratios >= 2 / 3).long()
```

低、中、高对应 1、2、3。这件外套的 `attributes` 是 `[2, 2, 1]`。编号 0 留给不提供属性的对照组。

<br>

### 3.2 两路特征在哪里合在一起

[select_inputs](../run/data.py#L54) 用 `upper[:, 14:] = 0` 遮住下半图。图像分支收到的仍是 $28\times28$ 的图片。属性分支只接收三个编号。

```text
遮住下半部的图像 → 展平为 784 个数 → Linear + ReLU → 64 维 ─┐
                                                            ├→ 拼接成 76 维 → 64 维 → 10 类分数
三个属性编号     → 每个编号查出 4 个数 → 按顺序展开 → 12 维 ─┘
```

[FeatureFusion.forward](../run/model.py#L19) 中，前两行分别编码，第三行拼接，最后一行分类。

```python
image_features = self.image_encoder(images)
attr_features = self.embedding(attributes).flatten(1)
features = torch.cat((image_features, attr_features), dim=1)
return self.classifier(features)
```

**图像分支。** $x$ 是遮挡后展平的 784 个像素。$W_v$ 和 $b_v$ 是图像层学到的权重和偏置。ReLU 把负数变成 0，输出 64 维的 `image_features`。

$$
v=\operatorname{ReLU}(W_vx+b_v).
$$

**属性分支。** `nn.Embedding(4, 4, padding_idx=0)` 是一张 4 行、每行 4 个数的表 $E$。第 0 行固定为零，其他行随训练更新。编号 10 查了两次第 2 行，再查第 1 行。下面是种子 42 训练后的近似值。

$$
\begin{aligned}
E[2]&=(-1.703,-0.383,1.415,-0.036),\\
E[1]&=(0.097,0.819,0.361,-0.541),\\
u&=\operatorname{Concat}(E[2],E[2],E[1]).
\end{aligned}
$$

$u$ 对应 `attr_features`。即使两个编号相同，它们也占据不同位置，分类器能分清「整体」和「中间四列」。

**拼接与分类。** `dim=1` 沿特征方向拼接，批次里的样本数保持不变。$z$ 是 `features`，$h$ 是分类器的隐藏层输出，$s$ 是 10 个类别分数。$W_1,b_1$ 和 $W_2,b_2$ 分别是两层的权重和偏置。

$$
z=\operatorname{Concat}(v,u)\in\mathbb{R}^{76},\qquad
h=\operatorname{ReLU}(W_1z+b_1),\qquad s=W_2h+b_2.
$$

<br>

### 3.3 怎样选出类别和更新参数

[test](../run/train.py#L53) 用 `logits.softmax(dim=1)` 把分数转成概率，`argmax(dim=1)` 选出分数最高的类别。$p_k$ 是第 $k$ 类的预测概率，$j$ 遍历全部类别，$\hat y$ 是预测编号。

$$
p_k=\frac{\exp(s_k)}{\sum_{j=0}^{9}\exp(s_j)},\qquad
\hat y=\arg\max_k s_k.
$$

编号 10 的外套概率为 **78.33%**，套头衫为 **17.88%**，所以模型选择外套。编号 167 的运动鞋也得到 `[2, 2, 1]`，融合模型却把它认成短靴。三个粗略的占比保留不了所有轮廓细节。

[训练循环](../run/train.py#L33) 将原始分数 `logits` 和真实类别 `labels` 交给交叉熵函数。设一批有 $B$ 张图片，$y_i$ 是第 $i$ 张的真实类别，$p_{i,y_i}$ 是模型给该类别的概率。平均损失为

$$
L=-\frac{1}{B}\sum_{i=1}^{B}\log p_{i,y_i}.
$$

用编号 10 演示单张图的计算。真实类别是外套，所以取外套的概率，得到 $-\log(0.7833047)\approx0.2442$。这张图来自测试集，只用于说明计算过程。

```python
logits = model(images[batch], attributes[batch])
loss = F.cross_entropy(logits, labels[batch])
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

`zero_grad()` 清除上一批的梯度。`backward()` 经过拼接点，把前 64 维的梯度传给图像分支，后 12 维传给属性分支。Adam 更新两条分支和分类器。划分低、中、高的规则保持固定。

<br>

## 4. 运行实验

从仓库根目录运行。程序复用 [03.Classification](../../../Deep-Learning/03.Classification/docs/README.md) 的 Fashion-MNIST 缓存，缺少数据时自动下载。

```bash
cd Multimodal-Learning/01.Feature-Fusion
python -m pip install -r requirements.txt
python main.py
```

本次在 CPU 上训练。若已配置好 Conda 环境 `RL`，进入实验目录后直接运行 `conda run -n RL python main.py`。

[配置文件](../run/configs.json) 固定划分种子为 42。每类取 5,400 张训练、600 张验证，官方测试集共 10,000 张。训练种子分别为 42、43、44。同一种子下，四组使用相同的初始参数和样本顺序，各自用 Adam 训练 10 轮，批量 256，学习率 $0.001$。

<br>

## 5. 实验结果

前四组各自训练。最后一组沿用训练好的融合模型，在测试时[打乱整组属性](../run/train.py#L108)，图像、标签和模型权重都不变。验证列取第 10 轮的三次平均值，测试列给出三次结果和平均值。

| 输入 | 验证均值 | 种子 42 | 种子 43 | 种子 44 | 测试均值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 只看上半图 | 82.30% | 81.94% | 81.23% | 81.05% | 81.41% |
| 只看三个属性 | 33.46% | 33.75% | 33.77% | 33.75% | 33.76% |
| **上半图＋属性** | **82.87%** | **82.57%** | **81.58%** | **81.36%** | **81.84%** |
| 完整图像 | 86.97% | 86.62% | 86.50% | 87.02% | 86.71% |
| 上半图＋打乱的属性 | — | 77.23% | 76.61% | 77.20% | 77.01% |

| 左图对比上半图和融合模型的验证准确率。右图给出五组测试均值，误差线为三个种子的标准差。 |
| :---: |
| ![Fashion-MNIST 验证准确率曲线与测试准确率对比](../output/training.png) |

融合比只看上半图平均提高 **0.43 个百分点**，每 10,000 张平均多认对 43 张。种子 42 下，有 332 张从错变对，也有 269 张从对变错。前面的样例图按测试集顺序取每种情况的第一张。

打乱配对后，准确率比正确配对低 **4.82 个百分点**。模型确实用到了属性，但三个档位值只补回了部分信息。能拿到完整图片时，直接用完整图像的准确率最高。[查看逐轮数据、属性向量和预测概率](../output/results.json)
