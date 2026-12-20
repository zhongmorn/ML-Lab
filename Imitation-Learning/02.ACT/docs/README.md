# ACT（用 Transformer 预测动作块）
中文 | [English](README.en.md)

给定当前坐标和目标，一次预测接下来的多个动作。原论文用 ACT 做双臂操作，这里用同样的动作块和条件变分自编码器思路做二维到达实验。[ACT 论文](https://arxiv.org/abs/2304.13705)

<br>

## 目录

```text
02.ACT
├── main.py             # 实验入口
├── requirements.txt    # Python 依赖
├── run
│   ├── agent.py        # Transformer 策略与 CVAE 损失
│   └── configs.json    # 训练与动作块参数
└── output              # 实验结果
```

BC 和 ACT 共用同一个模拟环境、专家和评估流程。[共用实验代码](../../experiment.py)

<br>

## ACT 怎样从一个观察预测 8 步动作

在这个二维小车实验里，**ACT 每次读入当前位置和目标位置，一次输出 8 个动作。小车最多执行前 4 个，然后读取实际到达的位置，再预测一组新的 8 步。** 下面用同一条示范，从准备数据走到实际执行。

### 1. 准备输入和示范动作

小车在第 $t$ 步的观察为 $o_t=(x_t,y_t,g_x,g_y)$。$(x_t,y_t)$ 是当前位置，$(g_x,g_y)$ 是目标位置。动作 $a_t=(a_{t,x},a_{t,y})$ 有两个分量，均在 $[-1,1]$。例如模型输出 $(1,0.5)$，本步位移就是 $0.15(1,0.5)=(0.15,0.075)$，环境再把新位置截在场地内。[位移计算](../../experiment.py#L29)

设 $p_t=(x_t,y_t)$、$g=(g_x,g_y)$，分别是当前位置和目标。下面第一式就是 `demonstrations` 中计算专家动作的规则，上标 $*$ 标出专家动作。第二式就是 `step` 更新位置的规则。两处 $\operatorname{clip}$ 都逐个坐标截断。

$$
a^*_t=\operatorname{clip}\!\left(\frac{g-p_t}{0.15},-1,1\right),\qquad
p_{t+1}=\operatorname{clip}(p_t+0.15a_t,-1,1).
$$

设小车从 $(0,0)$ 出发，目标是 $(0.51,0.30)$。专家走了 4 步，所以从 $t=0$ 取出的 8 步训练标签如下。

| 标签位置 $j$ | 专家动作 $a^*_{t+j}$ | 执行后的坐标 | `valid` |
| ---: | --- | --- | --- |
| 0 | $(1,1)$ | $(0.15,0.15)$ | True |
| 1 | $(1,1)$ | $(0.30,0.30)$ | True |
| 2 | $(1,0)$ | $(0.45,0.30)$ | True |
| 3 | $(0.4,0)$ | $(0.51,0.30)$ | True |
| 4–7 | 补零 | 已结束 | False |

代码从当前位置对应的动作开始切片，只取同一条示范轨迹里的后续动作。`chunk_size` 就是 $K$，默认 8。`length` 是这个窗口里实际有几步，只有前 `length` 个槽参与学习。

```python
sequence = actions[index:index + chunk_size]
length = len(sequence)
chunk = np.zeros((chunk_size, 2), dtype=np.float32)
chunk[:length] = sequence
observations.append(state)
targets.append(chunk)
masks.append(np.arange(chunk_size) < length)
```

一批 $B$ 条训练样本交进 `loss(states, actions, valid)` 时，三个张量的形状分别是 $B\times4$、$B\times8\times2$、$B\times8$。实际运行时，机器人只把当前观察交给 `predict(states)`。一辆小车的输入形状是 $1\times4$。[构造示范样本](../../experiment.py#L49) · [单步动作预测 BC](../../01.BC/docs/README.md)

<br>

### 2. 训练时把示范压成一个向量 $z$

同一个观察可以接上不同的合理动作。ACT 用一个潜变量 $z$ 给解码器补充「专家这段动作是怎么走的」的信息。它是模型学出来的 8 维向量。这个 8 表示向量的特征数，动作块的 8 表示未来的步数。

`encode_style` 先把摘要、当前观察和 8 个专家动作拼成 10 个向量，每个向量有 32 个数。一个向量在 Transformer 里也叫一个 token。加上 `posterior_positions` 后，各槽带有自己的位置标记。`padding` 把补零动作遮住，摘要和观察始终可见。

```python
summary = self.summary.expand(states.size(0), -1, -1)
state = self.posterior_state(states).unsqueeze(1)
action_tokens = self.posterior_action(actions)
tokens = torch.cat((summary, state, action_tokens), dim=1)
```

```python
always_visible = valid.new_zeros((states.size(0), 2))
padding = torch.cat((always_visible, ~valid), dim=1)
encoded = self.posterior(tokens + self.posterior_positions, src_key_padding_mask=padding)
return self.style_distribution(encoded[:, 0]).chunk(2, dim=-1)
```

编码器让第 0 个向量汇总观察和有效示范。`encoded[:, 0]` 取出这个摘要，`style_distribution` 把它映射成 16 个数。`chunk(2, dim=-1)` 将这 16 个数对半分，得到 8 维均值 $\mu$ 和 8 维对数方差 $\ell$。然后按下面的式子采样 $z$。

$$
z=\mu+\exp(\ell/2)\odot\epsilon,\qquad \epsilon\sim\mathcal N(0,I).
$$

$\epsilon$ 是独立抽取的标准正态噪声，$I$ 是单位矩阵。$\ell$ 是方差取对数，所以 $\exp(\ell/2)$ 是标准差。$\odot$ 表示对应元素相乘。代码里的 `style` 就是 $z$。梯度可以经过这个计算回到 `mean` 和 `log_var`。

```python
mean, log_var = self.encode_style(states, actions, valid)
noise = torch.randn_like(mean)
style = mean + (0.5 * log_var).exp() * noise
prediction = self.decode_actions(states, style)
```

[示范编码](../run/agent.py#L42) · [采样与重建](../run/agent.py#L62)

<br>

### 3. 8 个查询槽同时读入观察，各算一个动作

解码器只接收当前观察 $o_t$ 和 $z$ 作为条件。代码先把两者分别映射成 32 维向量，再过一层上下文编码器。输出 `memory` 有两个槽，形状是 $B\times2\times32$。

```python
context = torch.stack((self.state_token(states), self.style_token(style)), dim=1)
memory = self.context_encoder(context)
```

模型还维护一组可学习的查询向量 $(u_0,\ldots,u_7)$。可以把 $u_j$ 看成第 $j$ 个动作的输出槽。第 0 槽对应现在，第 7 槽对应 7 步后。训练时每一槽都对齐示范的同一位置，所以模型会学到哪个槽该预测哪一步。`expand` 把同一组槽提供给这一批的每条样本。

```python
queries = self.action_queries.expand(states.size(0), -1, -1)
return self.action_head(self.decoder(queries, memory)).tanh()
```

这两行对应下面两式。$M$ 是 `memory`，$h_j$ 是解码器在第 $j$ 槽得到的 32 维向量。$W_a$ 和 $b_a$ 是 `action_head` 的权重和偏置，把 32 个数变成二维动作，再用 $\tanh$ 限制动作范围。$\hat a_{t+j\mid t}$ 表示用第 $t$ 步的观察预测第 $t+j$ 步的动作。

$$
(h_0,\ldots,h_7)=\operatorname{Decoder}\bigl((u_0,\ldots,u_7),M\bigr),
\qquad
\hat a_{t+j\mid t}=\tanh(W_a h_j+b_a),\quad j=0,\ldots,7 .
$$

解码器的交叉注意力让每个槽都能读取同一份观察和 $z$，自注意力让 8 个槽彼此交换信息。全部 8 个槽在一次前向传播中一起计算，**第 2 步的输出无需等第 1 步的动作执行完**。解码器把 $B\times8\times32$ 交给 `action_head`，得到 $B\times8\times2$。整块动作都以 $t$ 时刻的同一个观察为起点。[解码器实现](../run/agent.py#L55)

<br>

### 4. 用有效示范监督 8 个槽，再约束 $z$ 的分布

把第 $b$ 条样本第 $j$ 槽的预测动作记为 $\hat a_{b,j}$，专家动作为 $a^*_{b,j}$，有效标记为 $m_{b,j}$。它们依次对应 `prediction`、`actions`、`valid`。重建损失先对每步的两个动作分量取绝对误差，再平均所有有效步。

$$
L_{\mathrm{act}}=
\frac{\sum_{b,j}m_{b,j}\lVert\hat a_{b,j}-a^*_{b,j}\rVert_1}{2\sum_{b,j}m_{b,j}}.
$$

```python
error = (prediction - actions).abs().mean(dim=-1)
reconstruction = error.masked_fill(~valid, 0).sum() / valid.sum()
```

用第 1 步的例子手算。如果前三个动作都预测准确，第 4 个预测成 $(0.6,0)$、专家是 $(0.4,0)$，两个分量的误差之和就是 $0.2$。只有 4 步有效，每步两个分量，所以 `reconstruction` 是 $0.2/(4\times2)=0.025$。后四个补零位置的预测不计入损失。

训练还有一项 KL 散度，衡量学到的高斯分布与标准正态先验的差距。$d$ 是 $z$ 的维度编号，$D=8$，$B$ 为批次大小。代码先对各维求和，再对样本取平均。

$$
L_{\mathrm{KL}}=\frac{1}{2B}\sum_{b=1}^{B}\sum_{d=1}^{D}
\bigl(\mu_{b,d}^2+\exp(\ell_{b,d})-1-\ell_{b,d}\bigr),
\qquad
L=L_{\mathrm{act}}+\lambda L_{\mathrm{KL}} .
$$

```python
kl = 0.5 * (mean.square() + log_var.exp() - 1 - log_var).sum(dim=-1).mean()
return reconstruction + self.kl_weight * kl
```

$\lambda$ 对应 `kl_weight`，本实验为 $0.01$。这项约束增加了训练时的 $z$ 与推理时所用的先验之间的一致性。训练循环对总损失调用 `loss.backward()`，再用 Adam 更新参数。[损失实现](../run/agent.py#L70) · [训练循环](../../experiment.py#L162)

<br>

### 5. 实际运行时用 $z=0$，执行前 4 步再看位置

到了实际执行阶段，未来的专家动作还没发生。`predict` 直接用标准正态先验的均值 $z=0$，再把当前观察送入同一个解码器。

```python
style = states.new_zeros((states.size(0), self.style_size))
return self.decode_actions(states, style)
```

`chunk_size=8` 控制一次**预测多少步**。`action_steps=4` 控制一次**执行多少步才重新观察**。预测结果 `agent.predict(state)` 的形状为 $1\times8\times2$。`[0, :action_steps]` 去掉批次维、取前 4 个动作。仿真仍然每次走一步，到达目标或用完 24 步时可以提前结束。

```python
state = torch.from_numpy(np.concatenate((position, goal))).unsqueeze(0)
actions = agent.predict(state)[0, :action_steps].numpy()
for action in actions:
    position = step(position, action)
    path.append(position.copy())
    if len(path) > MAX_STEPS or np.linalg.norm(goal - position) <= GOAL_RADIUS:
        break
```

第一次用 $o_t$ 算出 8 步，执行 $t$ 到 $t+3$。只要任务还在继续，第 $t+4$ 步就用小车**实际到达**的位置形成 $o_{t+4}$，从头算一个新动作块。旧块里剩下四步由新预测替代。这叫**滚动时域控制**，也就是先规划一段，执行一部分，再根据最新状态规划。

选 4 是这个实验的折中。每走一步就重算，能更快纠偏，但模型调用更频繁。一次走完整个 8 步，调用更少，但偏差要等更久才能修正。当前的实测结果使用 4 步设置，其他执行长度还没有做对照。[推理代码](../run/agent.py#L79) · [执行循环](../../experiment.py#L72) · [动作块配置](../run/configs.json) · [ACT 作者项目](https://tonyzhaozh.github.io/aloha/)

<br>

## 运行实验

从仓库根目录执行。

```bash
python -m pip install -r Imitation-Learning/02.ACT/requirements.txt
python Imitation-Learning/02.ACT/main.py
```

默认用 CPU 训练 20 轮，使用 128 条专家轨迹和 32 条独立的验证轨迹。闭环评估另用 32 组起点和目标。24 步内到达目标半径 $0.04$ 内算成功。[训练配置](../run/configs.json)

<br>

## 实验结果

| 训练前到达 | 训练后到达 | 第 20 轮验证首步 MAE | 训练后平均终点距离 |
| ---: | ---: | ---: | ---: |
| 0/32 | 29/32（90.6%） | 0.0689 | 0.0486 |

验证时用 $z=0$，将动作块的第一步和专家动作比较，这样可以和 BC 的单步误差对照。评估时按块执行，每次最多走 4 步就重新预测。右图是 32 组评估中的前 4 条轨迹，阴影标出目标半径。[完整指标](../output/results.json)

| 损失曲线与到达轨迹 |
| :---: |
| ![训练、验证和目标到达结果](../output/training.png) |
