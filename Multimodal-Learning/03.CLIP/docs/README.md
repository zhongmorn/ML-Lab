# CLIP | 照片与描述的双向检索
中文 | [English](README.en.md)

[从一张照片读懂 CLIP（PDF，10 页）](CLIP-Guide.pdf) · 看图文怎样配对、打分，再用真实排名算一次 R@5。

<br>

## 1. 目录

```text
03.CLIP
├── main.py             # 运行实验并保存结果
├── requirements.txt    # Python 依赖
├── run
│   ├── configs.json    # 实验组、种子和训练参数
│   ├── data.py         # 图文配对、缓存和数据划分
│   ├── encoders.py     # 提取图片与句子特征
│   ├── model.py        # 投影层和双向对比损失
│   ├── train.py        # 训练并用验证集选模型
│   └── retrieval.py    # 排名、计算命中率和校正分数
├── tools
│   └── plot.py         # 画检索结果和验证曲线
└── output              # 实验结果
```

<br>

## 2. R@5 是什么意思

**每次搜索只看前 5 名。只要其中有一个标注的正确答案，这次搜索就算命中。** R@5（Recall at 5）就是命中的查询次数占全部查询次数的比例。

同一批测试数据上，原版图找文、文找图的 R@5 分别是 **48.00%**、**39.36%**。使用预训练 [CLIP](https://arxiv.org/abs/2103.00020)、训练两侧的投影层并校正分数后，三次训练的平均值达到 **94.40%**、**88.05%**。

| 查询方向 | 每次从哪里选 | 怎样才算命中 |
| --- | --- | --- |
| 图找文 | 5,000 条描述 | 这张图的 5 条原配描述中，任意一条排进前 5 名 |
| 文找图 | 1,000 张照片 | 这句话对应的那张照片排进前 5 名 |

举个例子，第一张测试图里有两只狗在雪地里玩耍，对应描述编号 0 到 4。原版模型返回 `[4957, 4997, 4, 1878, 1774]`。编号 4 排第 3，这次查询在 R@1 中记 0，在 R@5 中记 1。即使前五名里还有其他正确描述，也只记 1 次。

$$
\mathrm{R@}K=\frac{1}{N}\sum_{i=1}^{N}\mathbf{1}\{r_i\le K\}\times100\%.
$$

$N$ 是查询总数，$K$ 表示看前几名，$r_i$ 是第 $i$ 次查询里第一个正确结果的排名，从 1 开始。$\mathbf{1}$ 在条件成立时取 1，否则取 0。这里采用[图文检索常用的命中口径](https://github.com/LAION-AI/CLIP_benchmark/blob/main/clip_benchmark/metrics/zeroshot_retrieval.py)。

[评估代码](../run/retrieval.py#L13) 中，`scores` 的每行是一张图，每列是一句话。每图五句连续排列，所以描述编号整除 5 就能找到对应的图片编号。

```python
text_order = scores.argsort(dim=1, descending=True, stable=True)
image_order = scores.T.argsort(dim=1, descending=True, stable=True)
text_hits = text_order[:, :10] // 5 == ids[:, None]
image_hits = image_order[:, :10] == ids.repeat_interleave(5)[:, None]
```

[recall](../run/retrieval.py#L7) 中的 `hits[:, :k].any(dim=1)` 检查每行前 $k$ 项里是否至少有一个正确答案。分数相同时，原始编号更小的候选排在前面。

<br>

## 3. 原来的分数为什么不高

原版在 CPU 上用种子 42 训练 15 轮，验证集选中第 7 轮。重跑得到相同结果。图找文命中 480/1,000 次，R@5 为 **48.00%**。文找图命中 1,968/5,000 次，R@5 为 **39.36%**。

- **候选多，判分严格。** 其他照片也可能拍到雪地里的狗。只要不是原配图片，仍然算错。随机从候选中选 5 项，两种方向的命中率都约为 0.5%。
- **词频特征丢失词序。** 对 `a dog is chasing a man` 和 `a man is chasing a dog`，原版 TF-IDF 输出完全一样。两个句子描述的动作方向正好相反。
- **原来的图文编码器没有一起训练过。** 原版用 ResNet-18 的分类特征和 TF-IDF 词频特征，两个投影层只靠 6,000 张训练照片及其描述学习匹配。后面单独测量更换图像编码器、文字编码器和联合预训练模型的效果。

[数据划分](../run/data.py#L26) 沿用 [Flickr8k](https://doi.org/10.1613/jair.3994) 的文件清单。训练集、验证集、测试集分别有 6,000、1,000、1,000 张照片。每张照片的 5 句描述始终跟随它一起划分。核对了 8,000 个图片编号和 40,000 条配对，并用逐条排序独立复算了两种检索方向的命中率。

<br>

## 4. 原理与代码

### 4.1 输入怎样变成向量

| 输入 | 编码器 | 输出维度 | 保留的信息 |
| --- | --- | ---: | --- |
| 图片 | [ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) | 512 | 去掉最后的分类层，取整张图的特征 |
| 图片 | [ResNet-50 V2 权重](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html) | 2,048 | 更深的图像网络，同样去掉分类层 |
| 文字 | [TF-IDF](../run/data.py#L63) | 3,291 | 按词出现的次数和稀有程度加权，词表只用训练描述建立 |
| 文字 | [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | 384 | 先利用上下文编码每个词，再对有效词元取平均 |
| 图与文 | [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) | 各 512 | 两个编码器已经一起学过图文匹配 |

[center](../run/data.py#L93) 在对照组中去掉训练样本共有的部分，再把向量缩放到单位长度。设训练向量均值为 $\mu$，样本特征为 $x$，处理后的向量为 $\tilde{x}$。图像和文字各算一份均值，验证和测试沿用训练均值。

$$
\tilde{x}=\frac{x-\mu}{\lVert x-\mu\rVert_2}.
$$

```python
mean = features[:count].mean(dim=0)
return F.normalize(features - mean, dim=-1)
```

[MiniLM 编码](../run/encoders.py#L50) 中，`mask` 将补齐位置标成 0。分母只数真正参与计算的词元。

```python
states = model(**tokens).last_hidden_state
mask = tokens.attention_mask.unsqueeze(-1)
pooled = (states * mask).sum(dim=1) / mask.sum(dim=1)
```

<br>

### 4.2 图片和文字如何打分

[MiniCLIP.project](../run/model.py#L25) 用两个投影层 $f,g$ 把照片特征 $x_i$ 和描述特征 $c_j$ 映射到同一空间。`visual` 和 `text` 对应单位向量 $v_i,t_j$，点积 $S_{ij}$ 就是余弦相似度。

$$
v_i=\frac{f(x_i)}{\lVert f(x_i)\rVert_2},\qquad
t_j=\frac{g(c_j)}{\lVert g(c_j)\rVert_2},\qquad S_{ij}=v_i^\top t_j.
$$

```python
visual = F.normalize(self.image(photos), dim=-1)
text = F.normalize(self.text(captions), dim=-1)
```

```python
visual, text = self.project(photos, captions)
return visual @ text.flatten(0, 1).T
```

- 普通投影从随机权重开始，输出 128 维。
- [预训练 CLIP 直测](../run/encoders.py#L68) 直接比较两端的 512 维向量，无需在 Flickr8k 上训练。
- [训练 CLIP 投影层](../run/model.py#L7) 时，在两端各加一个 $512\times512$ 矩阵。`nn.init.eye_` 将其初始化为单位矩阵，起步时原向量保持不变。只更新新增的 524,288 个参数，原编码器保持冻结。

**Dropout 怎样抑制过拟合？** 训练时随机遮住一部分特征，让模型学会利用其他线索。[图像端的实现](../run/model.py#L7) 先做 `nn.Dropout`，再送入原来的线性层。三组分别遮图片、文字或两端，均使用原来的 ResNet-18 和 TF-IDF。

```python
self.image = nn.Sequential(nn.Dropout(dropout), self.image)
```

$$
x'_k=\frac{m_k x_k}{1-p},\qquad m_k\sim\mathrm{Bernoulli}(1-p).
$$

$x_k$ 是第 $k$ 个输入特征，$x'_k$ 是处理后的值。$p$ 对应 `dropout`，取 $0.3$。开关 $m_k$ 有 30% 的概率为 0，这一项就被遮住。其余特征除以 $0.7$，让平均值保持不变。执行 `model.eval()` 后，验证和测试直接用完整特征。

<br>

### 4.3 一张图片配五句话，损失怎样计算

[contrastive_loss](../run/model.py#L35) 的输入是一批 $B$ 张图片与 $5B$ 句话的分数表。取 $B=128$，形状就是 $128\times640$。温度 $\tau$ 对应 `temperature`，训练时把相似度除以它。温度越小，同样的差距经过 softmax 后越明显。

```python
logits = scores / temperature
owners = torch.arange(batch, device=scores.device).repeat_interleave(5)
targets = F.one_hot(owners, batch).T.float() / 5
image_loss = F.cross_entropy(logits, targets)
text_loss = F.cross_entropy(logits.T, owners)
return (image_loss + text_loss) / 2
```

以两张照片为例，`owners` 是 `[0,0,0,0,0,1,1,1,1,1]`。按行找描述时，第 0 张图片的前五列各占 0.2，其余为 0。按列找图时，每句只有一个正确的照片编号。

设 $P$ 和 $R$ 分别为对 $S/\tau$ 按行和按列做 softmax 后的概率。$M_i$ 是照片 $i$ 的五个描述编号，$o_j$ 是第 $j$ 句的原图编号。

$$
\begin{aligned}
L_I&=-\frac{1}{5B}\sum_{i=1}^{B}\sum_{j\in M_i}\log P_{ij},\\
L_T&=-\frac{1}{5B}\sum_{j=1}^{5B}\log R_{o_j,j},\\
L&=(L_I+L_T)/2.
\end{aligned}
$$

$L_I$ 对应 `image_loss`，$L_T$ 对应 `text_loss`。[训练循环](../run/train.py#L12) 用 Adam 最小化两者的平均值 $L$。检索时直接按相似度排序，给所有分数除以同一个正数不会改变排名。

<br>

### 4.4 怎样减少过于笼统的匹配

有的描述只提到「人在户外」，可能和许多照片都很像。我们参考[用查询库调整检索分数的思路](https://arxiv.org/abs/2112.12777)，用训练集估计每个候选有多容易和其他查询匹配。

[popularity](../run/retrieval.py#L40) 中，$c$ 是候选向量，$r$ 来自训练集参照库 $A$。图找文时 $A$ 是 6,000 张训练照片，文找图时 $A$ 是 30,000 条训练描述。$T$ 控制高相似度的影响，和训练损失里的 $\tau$ 分开选择。

$$
b(c)=T\log\left(\frac{1}{\lvert A\rvert}\sum_{r\in A}\exp(c^\top r/T)\right),\qquad
S'_{ij}=S_{ij}-\lambda\big[b(v_i)+b(t_j)\big].
$$

```python
scores = candidates @ reference.T
return temperature * (torch.logsumexp(scores / temperature, dim=1) - log(len(reference)))
```

[校正](../run/retrieval.py#L66) 后得到新分数 $S'_{ij}$。$b$ 是候选的扣分依据，$\lambda$ 对应 `weight`，决定扣多少。对固定图片查文字，$b(v_i)$ 对这一行都是常数，只有不同句子的 $b(t_j)$ 会改变排序。反向检索同理。

```python
test_scores -= weight * penalties(train, test, temp)
```

<br>

## 5. 实验结果

### 5.1 哪一步提高了 R@5

所有方法使用相同的测试集和完整候选库。训练组取种子 42、43、44 的均值，± 后是样本标准差，表示三次结果的波动大小，单位为百分点。冻结 CLIP 不更新权重，直接评估一次。

| 方法 | 图找文 R@5 | 文找图 R@5 |
| --- | ---: | ---: |
| ResNet-18 + TF-IDF | 47.27% ± 0.76 | 39.11% ± 0.23 |
| 原模型 + 图像端 Dropout | 48.13% ± 1.18 | 40.57% ± 0.34 |
| 原模型 + 文字端 Dropout | 45.50% ± 2.21 | 38.41% ± 0.65 |
| 原模型 + 双端 Dropout | 47.73% ± 1.45 | 39.87% ± 0.50 |
| 原模型 + 中心化和归一化 | 47.40% ± 0.10 | 39.73% ± 0.28 |
| ResNet-50 + TF-IDF | 58.20% ± 0.26 | 50.95% ± 0.80 |
| ResNet-18 + MiniLM | 49.60% ± 0.66 | 43.98% ± 0.18 |
| ResNet-50 + MiniLM | 59.33% ± 0.93 | 54.67% ± 0.39 |
| 预训练 CLIP 直测 | 91.90% | 80.80% |
| 预训练 CLIP + 分数校正 | 93.20% | 84.96% |
| CLIP + 训练投影层 | 93.07% ± 0.15 | 87.36% ± 0.22 |
| **CLIP + 训练投影层 + 分数校正** | **94.40% ± 0.10** | **88.05% ± 0.15** |

| 12 种方法在同一批查询上的 R@5，浅绿色标出验证集选中的方案 |
| :---: |
| ![图找文和文找图的前五名命中率](../output/training.png) |

- **Dropout 缓解了过拟合。** 只遮文字时，双向验证 R@5 从 43.86% 变为 43.75%。只遮图片时升到 45.09%，两端都遮时升到 45.15%。后两组仅差 0.06 个百分点。测试集上只遮图片的成绩更高。
- **换图片编码器带来的提升更大。** 第 5 至 8 行都先中心化再归一化。与第 5 行相比，单独换 ResNet-50 让文找图提高 11.22 个百分点，单独换 MiniLM 提高 4.25 个百分点。
- **主要提升来自图文联合预训练。** CLIP 直测的文找图已经达到 80.80%。再训练投影层提高 6.56 个百分点，随后校正分数又提高约 0.69 个百分点。
- **只增加轮次没有解决原模型的问题。** 原组合三次分别选中第 8、8、4 轮。到第 30 轮，平均训练损失从首轮的 4.07 降到 1.23，双向验证 R@5 却从各自最佳轮的平均 43.86% 降到 39.66%。两端都用 Dropout 时，第 30 轮仍有 44.26%。

第 1 行用原来的模型重新训练了三次。原版的 48.00% 和 39.36% 来自单次 CPU 运行。这次用 GPU 训练，打乱照片顺序和初始化权重各自使用独立的随机数生成器，保证同一种子下各组拿到相同的照片批次。

<br>

### 5.2 用验证集选择参数

[完整配置](../run/configs.json) 在 RTX 5080 上共训练 51 次，使用 Adam，每批 128 张照片，每次训练 30 轮。双向分数是图找文与文找图 R@5 的算术平均，两边各占一半。

1. 前八组固定学习率 $0.001$、温度 $0.07$。每组运行三次，共 24 次训练。
2. [CLIP 投影层](../run/train.py#L49) 比较 3 个学习率和 3 个温度，每组运行三次，共 27 次训练。每次保留验证集最优轮次，再按三个种子的平均验证分选择参数。选中学习率 $3\times10^{-5}$、温度 $0.02$。
3. [分数校正](../run/retrieval.py#L54) 分别在冻结和训练投影层的版本上比较 16 组参数，复用已有特征。两组都选中 $T=0.02$、$\lambda=0.75$。训练投影后，校正使双向验证 R@5 从 91.64% 升至 92.11%。

| 上排比较原模型和双端 Dropout 的平均训练损失与验证命中率。下排展示 CLIP 校正前的 9 组参数和选中轮次。 |
| :---: |
| ![过拟合对照、CLIP 参数选择与三次训练的验证曲线](../output/validation.png) |

| 种子 | 选中轮次 | 校正后图找文 R@5 | 校正后文找图 R@5 |
| ---: | ---: | ---: | ---: |
| 42 | 16 | 94.50% | 87.88% |
| 43 | 27 | 94.40% | 88.16% |
| 44 | 27 | 94.30% | 88.12% |

<br>

### 5.3 前 1、5、10 名的命中率

| 最终方案 | R@1 | R@5 | R@10 |
| --- | ---: | ---: | ---: |
| 图找文 | 80.67% | 94.40% | 97.07% |
| 文找图 | 64.87% | 88.05% | 94.00% |

校正分数也会把一部分正确结果挤出前五。以种子 42 为例，5,000 次文找图中，校正让 122 次未命中变成命中，也让 84 次原本命中的查询掉出前五。总命中数从 4,356 增至 4,394，净增 38 次。三次训练的图找文平均 R@10 则从 97.30% 略降到 97.07%。

同一张照片的描述也有差别。对第一张测试图，种子 42 的最终模型用“栅栏前雪地里的狗”找图，原图排第 21。换成“两只棕色的狗在雪地里打闹”，原图排第 1。两句都符合照片，第二句多了数量、颜色和动作等线索。

这里只测了 Flickr8k 的固定划分。三次训练的波动反映随机初始化或批次顺序的影响，无法排除公开预训练模型曾经见过相似图片。[查看各组原始分数、轮次和排名](../output/results.json)

<br>

## 6. 运行实验

从仓库根目录运行。首次运行完整对照时会下载 [Flickr8k](https://github.com/jbrownlee/Datasets/releases/tag/Flickr8k)（[供非商业研究和教学使用](https://github.com/jbrownlee/Datasets/blob/master/Flickr8k_Dataset.names)）和预训练权重，合计约 2 GB。数据和提取好的特征放在用户主目录的 `.cache/ml-lab/flickr8k`，权重使用 PyTorch 和 Hugging Face 的缓存。

```bash
cd Multimodal-Learning/03.CLIP
python -m pip install -r requirements.txt
python main.py
```

已装好依赖的 `RL` 环境可以直接运行 `conda run -n RL python main.py`。程序优先使用 CUDA，也能在 CPU 上运行。

只想复现最后两行结果时，在 [configs.json](../run/configs.json) 中将下面五项改成所列值，其余配置保留。保留三个种子会得到三次结果，只跑一次可将 `seeds` 改成 `[42]`。每次运行会覆盖 `output` 里的同名结果文件。

```json
{
  "experiments": ["clip_tuned"],
  "clip_learning_rates": [0.00003],
  "clip_temperatures": [0.02],
  "correction_temperatures": [0.02],
  "correction_weights": [0.75]
}
```
