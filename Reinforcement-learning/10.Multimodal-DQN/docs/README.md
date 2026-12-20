# 多模态 DQN
中文 | [English](README.en.md)

小车看一张 $5\times5$ 的 RGB 网格图，按文字指令走到红格或蓝格。两格一直同时出现在图中。画面告诉小车两个目标的位置，指令告诉它这次该去哪个。

<br>

## 目录

```text
10.Multimodal-DQN
├── main.py             # 实验入口
├── requirements.txt    # Python 依赖
├── run
│   ├── agent.py        # 图文融合与 DQN 更新
│   ├── environment.py  # 网格图、指令与奖励
│   ├── train.py        # 训练、回放与评估
│   ├── plot.py         # 训练曲线、对照和路线
│   └── configs.json    # 实验参数
└── output              # 实验结果
```

<br>

## 输入、动作和奖励

| 项目 | 本实验中的值 |
| --- | --- |
| 图像 `image` | $3\times5\times5$，红、绿、蓝通道各有一个亮点。绿点是小车。 |
| 指令 `tokens` | `go to red` 转成 `[0, 1, 2]`，`go to blue` 转成 `[0, 1, 3]`。 |
| 动作 `action` | 上、下、左、右。每步移动一格，越界时留在边界。 |
| 奖励 `reward` | 到达指定目标 $+1$，碰到另一个颜色的格子 $-1$，其他步 $-0.02$。 |

走到任一颜色格都会终止本轮。最多走 16 步，走满仍未碰到目标格时截断。这两个词条模板和四词词表用于把问题缩小到「能不能把颜色词和图中的目标对应起来」。[环境实现](../run/environment.py)

<br>

## 从两种输入到四个动作分数

1. **读图。** 代码给每个像素行列分配 $[-1,1]$ 内的坐标。颜色通道 $I^c$ 里只有一个值为 1 的像素。将整个通道分别与行坐标和列坐标相乘再求和，就得到这一个亮点的位置 $p_c$。$i,j$ 是行列索引，$r_i,s_j$ 是对应的归一化坐标。

   $$
   p_c=\left(\sum_{i,j} I^c_{ij}r_i,\ \sum_{i,j} I^c_{ij}s_j\right).
   $$

   `rows`、`columns` 就是两次求和的结果。用绿色位置 $p_g$ 表示小车，再算两个目标相对小车的位移。`image_features` 按顺序拼成 $[p_g,\ p_r-p_g,\ p_b-p_g]$，共 6 个数。这里的位置是从输入像素算出来的。

2. **读指令。** `self.words` 把每个编号映射成 8 个可学习的数。`flatten` 按词序拼起来，得到 $3\times8=24$ 个数。
3. **决定方向。** `torch.cat` 把 6 个图像特征和 24 个文字特征拼成 30 个数。`self.head` 输出 4 个分数 $Q_\theta(o,a)$，估计在观察 $o=(\mathrm{image},\mathrm{tokens})$ 下先走方向 $a$，以后能拿多少折扣回报。$\theta$ 是在线网络参数。评估时 `argmax` 选择得分最高的方向。训练时用 $\epsilon$-greedy，以概率 $\epsilon$ 随机试一个方向。[图文融合与动作选择](../run/agent.py#L9)

```python
image_features = torch.cat((position, red - position, blue - position), dim=1)
text_features = self.words(tokens.long()).flatten(start_dim=1)
return self.head(torch.cat((image_features, text_features), dim=1))
```

<br>

## DQN 怎样从奖励学习

每走一步，训练循环就把当前图文、动作、奖励、下一步图文和终止标记放进经验回放。抽出一批后，在线网络评价**当时实际做过的动作**。目标网络则给下一张图和同一条指令打分，取四个方向中最高的分数。

$$
y=r+\gamma(1-d)\max_{a'}Q_{\bar\theta}(o',a').
$$

这里 $r$ 是实际奖励，$o'$ 是下一步图文，$a'$ 遍历四个方向。$\gamma=0.95$ 是折扣，$d$ 在碰到任一颜色格时为 1。$Q_{\bar\theta}$ 是每 200 次更新同步一次的目标网络。步数截断只结束采样，$d$ 仍为 0。

```python
q = self.online(images, tokens).gather(1, actions.long().unsqueeze(1)).squeeze(1)
```

`gather` 从四个分数里取出实际动作的分数。下面的 `target` 就是公式里的 $y$。`smooth_l1_loss` 拉近 `q` 和 `target`，Adam 更新在线网络。学习信号来自走出来的奖励。

```python
with torch.no_grad():
    next_q = self.target(next_images, next_tokens).max(dim=1).values
    target = rewards + self.gamma * (~terminated) * next_q
```

[DQN 更新代码](../run/agent.py) · [DQN 原论文](https://doi.org/10.1038/nature14236) · [视觉语言任务相关论文](https://arxiv.org/abs/1706.07230)

<br>

## 运行实验

在仓库根目录运行。默认使用种子 42，在 CPU 上训练 3,000 轮，保存指标和结果图。[配置文件](../run/configs.json)

```bash
python -m pip install -r Reinforcement-learning/10.Multimodal-DQN/requirements.txt
python Reinforcement-learning/10.Multimodal-DQN/main.py
```

<br>

## 实验结果

评估使用 128 个训练时排除的布局。每个布局分别输入红、蓝指令，总计 256 次。每组对照保持实际任务和奖励一致，在推理时将画面置零，或将送进模型的词元固定为红色指令。

| 评估输入 | 到达指定目标 | 走错目标 | 超时 | 两条指令都成功的布局 |
| --- | ---: | ---: | ---: | ---: |
| 训练前，图像＋指令 | 22/256（8.6%） | 22 | 212 | 0/128 |
| 训练后，图像＋指令 | 227/256（88.7%） | 0 | 29 | 101/128 |
| 训练后，画面置零 | 28/256（10.9%） | 29 | 199 | 1/128 |
| 训练后，固定为红色指令 | 113/256（44.1%） | 113 | 30 | 0/128 |

完整输入下，101 个布局切换指令后也能到达另一颜色，剩下的失败来自超时。两种输入对照是在同一个训练后模型上运行的。结果来自种子 42 和两条固定指令。

图下方是同一个测试布局在两条指令下的轨迹。绿色圆点为起点，白色圆点为实际终点。[完整指标](../output/results.json)

| 训练成功率、输入对照与配对轨迹 |
| :---: |
| ![多模态 DQN 的训练、评估和轨迹](../output/training.png) |
