# DDPG
中文 | [English](README.en.md)

用连续的力控制摆杆、过山车和小车倒立摆。

<br>

## 目录

```text
09.DDPG
├── main.py             # 实验入口
├── requirements.txt    # 运行依赖
├── run
│   ├── agent.py        # 策略、Q 网络与更新
│   └── configs.json    # 训练和评估参数
└── output              # 实验记录与结果图
```

两种连续控制算法共用经验回放、训练和评估流程。[训练代码](../../continuous_control.py)

<br>

## 三个连续控制任务

| 环境 | 输入状态 $s$ | 策略输出的动作 $a$ | 一轮怎样计分和结束 |
| --- | --- | --- | --- |
| 摆杆 `Pendulum-v1` | $\cos\beta,\sin\beta,\dot\beta$ | 绕轴施加扭矩，$[-2,2]$ | 直立角为 0。偏角、转速和用力都会扣分，200 步结束。 |
| 过山车 `MountainCarContinuous-v0` | 小车位置 $x$、速度 $v$ | 向左或向右推，$[-1,1]$ | 每步扣 $0.1a^2$，到达右坡终点另得 100 分。默认终点条件为 $x\ge0.45$ 且 $v\ge0$，最多 999 步。 |
| 小车倒立摆 `InvertedPendulum-v5` | 小车位置、杆的倾角、车速、杆的角速度 | 对小车施加水平力，$[-3,3]$ | 杆从接近直立处开始，每保持健康一步得 1 分。倾角绝对值超过 0.2 弧度或状态出现非有限值就终止，最多 1,000 步。 |

摆杆的当步奖励为 $r=-(\beta^2+0.1\dot\beta^2+0.001a^2)$，其中 $\beta$ 是相对直立方向的摆角，取值在 $[-\pi,\pi]$ 内，$\dot\beta$ 是角速度。靠近直立、低速且少用力时，奖励接近 0。

过山车的发动机很弱。车需要先向左积累速度，再借下坡的势头冲上右坡。设动作是 $a_t$，在速度和位置触及边界前，下一步由下式给出。

$$
v_{t+1}=v_t+0.0015a_t-0.0025\cos(3x_t),\qquad x_{t+1}=x_t+v_{t+1}.
$$

推车会马上扣分，而到顶奖励要等很多步才出现。小车倒立摆每站稳一步就能拿分。摆杆则可以从下方起摆，训练要兼顾摆起、减速和站稳。[摆杆](https://gymnasium.farama.org/environments/classic_control/pendulum/) · [连续动作过山车](https://gymnasium.farama.org/environments/classic_control/mountain_car_continuous/) · [MuJoCo 倒立摆](https://gymnasium.farama.org/environments/mujoco/inverted_pendulum/)

<br>

## DDPG 怎样学会选动作

Actor–Critic（AC）说的是分工。Actor 根据状态选动作，Critic 估计这个动作能带来多少回报。DDPG 的“确定性”可以从两行代码看出来。第一行直接算出推力。第二行把这个推力交给 Critic 打分，让 Actor 学会往评分更高的方向调。

```python
policy_actions = self.policy_action(self.actor, states)
actor_loss = -self.critic(torch.cat((states, policy_actions), dim=-1)).mean()
```

以随机策略的 AC（如 A2C）作对照，它在训练时从策略分布里抽一个动作，根据这次动作比预期好多少，调整抽到它的可能性。DDPG 的 Actor 直接输出一个连续动作。输入和权重固定，动作就固定。更新它时，要算的是 **改变推力会怎样改变评分**。下面按代码执行顺序看这个区别。

<br>

### 1. 建立 Actor 和 Critic，看看各自输入什么、输出什么

```python
self.actor = make_network(observation_size, config["hidden_size"], action_size)
self.critic = make_network(observation_size + action_size, config["hidden_size"], 1)
self.target_actor = deepcopy(self.actor).requires_grad_(False)
self.target_critic = deepcopy(self.critic).requires_grad_(False)
```

| 代码 | 输入 → 输出 | 在过山车里是什么意思 |
| --- | --- | --- |
| `self.actor` 和 `policy_action` | 状态 $s$ → 原始输出 $z_\theta(s)$ → 推力 $\mu_\theta(s)$ | 输入位置和速度，输出一个推力。网络宽度是 $2\to128\to128\to1$。$\theta$ 是 Actor 的权重和偏置。 |
| `self.critic` | 状态 $s$ 和动作 $a$ → 评分 $Q_\phi(s,a)$ | 输入位置、速度、推力，输出一个分数。网络宽度是 $3\to128\to128\to1$。$\phi$ 是 Critic 的权重和偏置。 |

两者各有两层带 ReLU 的隐藏层，各用自己的 Adam 优化器。`target_actor` 和 `target_critic` 是这两个网络的副本，专门给下一步算参考分数。下面用横杠 $\bar\mu$ 和 $\bar Q$ 表示它们。[网络结构](../run/agent.py#L11) · [创建网络和优化器](../run/agent.py#L47)

评分的含义可以写成 $Q^\mu(s,a)=\mathbb E_\mu[G_t\mid s_t=s,a_t=a]$。竖线右边给定起点和第一步动作。之后按策略 $\mu$ 行动，对可能得到的回报取平均。这里 $G_t=r_t+\gamma r_{t+1}+\gamma^2r_{t+2}+\cdots$，$r_t$ 是第 $t$ 步的奖励，$\gamma=0.99$ 是折扣。Critic 的输出 $Q_\phi$ 就是在估计这个平均值。下面第 3 步说明代码用什么目标来学它。

<br>

### 2. Actor 先决定推力，采集经验时才加噪声

给定状态 $s$，Actor 的最后一层输出一个数 $z_\theta(s)$。设环境允许的动作范围是 $[l,h]$，中点是 $b=(h+l)/2$，半宽是 $c=(h-l)/2$。`policy_action` 做的变换是

$$
\mu_\theta(s)=b+c\tanh\bigl(z_\theta(s)\bigr).
$$

```python
return self.center + self.scale * torch.tanh(policy(observations))
```

`policy(observations)` 就是 $z_\theta(s)$，`self.center` 是 $b$，`self.scale` 是 $c$。这行只有网络前向计算和缩放。给同一辆车相同的位置和速度，只要权重没更新，每次都会给出同一个推力。[确定性动作的实现](../run/agent.py#L60)

与环境交互时，`act` 才根据 `explore` 决定是否加噪声。

```python
action = self.policy_action(self.actor, state)
if explore:
    action = action + torch.randn_like(action) * self.scale * self.exploration_std
return action.clamp(self.low, self.high).numpy()
```

热身之后，训练用 `explore=True`。实际执行的动作是 $a=\operatorname{clip}(\mu_\theta(s)+c\sigma\epsilon,l,h)$。$\epsilon$ 是 `randn_like` 抽到的标准正态噪声，$\sigma$ 是配置里的 `exploration_std`，`clamp` 把越界动作截回上下限。热身阶段直接从环境的动作空间随机取动作。评估用 `explore=False`，直接执行 $\mu_\theta(s)$。[采集和存储经验](../../continuous_control.py#L118) · [评估](../../continuous_control.py#L53)

下面三个变量都叫“动作”，但来源和用途各有区别。表中的推力是假设值，用于后面的手算。

| `Agent.update` 里的变量 | 动作来自哪里 | 谁用它 |
| --- | --- | --- |
| `actions`，$a_i$ | 环境在当前状态实际执行的推力，如 $0.40+0.05=0.45$，随经验存入回放池 | 在线 Critic 学习如何评价这个已执行的动作 |
| `next_actions`，$\bar\mu(s'_i)$ | 目标 Actor 在**下一状态**直接给出的推力，如 $0.30$ | 目标 Critic 给下一步打分，算出训练目标 |
| `policy_actions`，$\mu_\theta(s_i)$ | 当前 Actor 对**当前状态**重新计算的推力，如 $0.40$ | 更新 Actor 时，求评分在这个推力处的斜率 |

<br>

### 3. 更新 Critic，给实际执行过的动作打分

每批从回放池抽 $B=128$ 条经验，$i$ 是其中一条的编号。`states, actions, rewards, next_states, terminated` 依次对应 $(s_i,a_i,r_i,s'_i,d_i)$。撇号表示下一状态。真正终止时 $d_i=1$，仅达到时间上限时 $d_i=0$。

先用两个目标网络算出参考分数 $y_i$。下列三式与 `with` 块里的三行一一对应。

$$
a'_i=\bar\mu(s'_i),\qquad
q'_i=\bar Q(s'_i,a'_i),\qquad
y_i=r_i+\gamma(1-d_i)q'_i.
$$

```python
with torch.no_grad():
    next_actions = self.policy_action(self.target_actor, next_states)
    next_q = self.target_critic(torch.cat((next_states, next_actions), dim=-1))
    target = rewards + self.gamma * (1 - terminated) * next_q
```

`next_actions` 是 $a'_i$，也由确定性策略直接算出。`next_q` 是下一步的评分 $q'_i$，`target` 是加上当步奖励后的 $y_i$。`torch.cat` 把每条状态和对应动作并排拼起来给 Critic 读。`no_grad()` 让这次算出的参考分数在反向传播时保持固定。[目标分数](../run/agent.py#L84)

再让在线 Critic 给回放中的动作 $a_i$ 打分。预测记为 $q_i$，损失 $L_Q$ 是每条经验的预测误差平方后取平均。

$$
q_i=Q_\phi(s_i,a_i),\qquad L_Q=\frac{1}{B}\sum_{i=1}^B(q_i-y_i)^2.
$$

```python
q = self.critic(torch.cat((states, actions), dim=-1))
critic_loss = nn.functional.mse_loss(q, target)
self.critic_optimizer.zero_grad()
critic_loss.backward()
self.critic_optimizer.step()
```

`q` 对应 $q_i$，`mse_loss(q, target)` 对应 $L_Q$。后三行先清掉旧梯度，再求损失对 Critic 参数 $\phi$ 的梯度，最后用 Adam 更新 $\phi$。[Critic 更新](../run/agent.py#L92)

<br>

### 4. 更新 Actor，沿着 Critic 对推力的斜率调整

还是同一批状态，这次 Actor 要找的是“我现在给出的推力能拿几分”。用当前 Actor 的输出代入刚更新过的 Critic，再对这批评分取平均，就得到 Actor 想提高的目标 $J$。代码最小化损失，所以用 $L_\mu=-J$。

$$
J(\theta)=\frac{1}{B}\sum_{i=1}^{B}Q_\phi\bigl(s_i,\mu_\theta(s_i)\bigr),
\qquad L_\mu=-J(\theta).
$$

```python
self.critic.requires_grad_(False)
policy_actions = self.policy_action(self.actor, states)
actor_loss = -self.critic(torch.cat((states, policy_actions), dim=-1)).mean()
self.actor_optimizer.zero_grad()
actor_loss.backward()
self.actor_optimizer.step()
self.critic.requires_grad_(True)
```

`policy_actions` 来自 $\mu_\theta(s_i)$。`actor_loss` 对应 $L_\mu$。`actor_loss.backward()` 沿着“权重改变推力，推力改变评分”这条路径求导。对本实验的一维推力，链式法则写成

$$
\nabla_\theta L_\mu=-\frac{1}{B}\sum_{i=1}^{B}
\left.\frac{\partial Q_\phi(s_i,a)}{\partial a}\right|_{a=\mu_\theta(s_i)}
\nabla_\theta\mu_\theta(s_i).
$$

第一个因子 $\partial Q_\phi/\partial a$ 来自 `self.critic`，回答“推力增大一点，评分会上升还是下降”。竖线指定了求斜率的位置，正是 `policy_actions`。第二个因子 $\nabla_\theta\mu_\theta(s_i)$ 来自 `policy_action`，回答“改动 Actor 的每个参数会怎样改变推力”。PyTorch 把这两段导数相乘。`requires_grad_(False)` 固定的是 Critic 的权重，评分对输入动作的导数仍然可用。最后 `actor_optimizer.step()` 据此更新 Actor。[确定性策略梯度的实现](../run/agent.py#L103) · [确定性策略梯度论文](https://proceedings.mlr.press/v32/silver14.html)

<br>

### 5. 两个目标网络怎样跟上来

```python
self.soft_update(self.target_actor, self.actor)
self.soft_update(self.target_critic, self.critic)
```

每轮更新末尾，以上两行分别处理 Actor 和 Critic。任选其中一个权重，$w$ 表示在线网络里的当前值，$\bar w$ 表示目标副本里的旧值。箭头表示把右侧算出的数写回左侧。更新比例 $\tau$ 来自 `self.tau`。

$$
\bar w\leftarrow\bar w+\tau(w-\bar w),\qquad \tau=0.005.
$$

```python
target_param.lerp_(online_param, self.tau)
```

这行只走两个权重之间距离的 $0.5\%$。例如 $\bar w=4$、$w=6$，新目标权重是 $4.01$。下次计算 $y_i$ 时，参考分数会随目标网络缓慢变化。[更新两份副本](../run/agent.py#L118) · [权重更新公式的实现](../run/agent.py#L129) · [DDPG 论文](https://arxiv.org/abs/1509.02971)

<br>

### 6. 用同一条过山车经验手算一遍

沿用第 2 步表里的推力，取 $B=1$。车还在坡上，$d=0$。下列评分和斜率是假设值，便于手算。

1. **采集。** Actor 在当前状态给出 $0.40$，加上这次的探索噪声 $0.05$，环境执行 $0.45$。当步奖励 $r=-0.1\times0.45^2=-0.02025$。
2. **学评分。** 在下一状态，目标 Actor 给出 $0.30$。假设目标 Critic 给它打 $8$ 分，那么 `target` 是 $-0.02025+0.99\times8=7.89975$。假设在线 Critic 对实际执行的 $0.45$ 打了 $7$ 分，这条经验的 `critic_loss` 就是 $(7-7.89975)^2\approx0.80955$。
3. **改推力。** 当前 Actor 对原状态仍输出 $0.40$。假设 Critic 在 $0.40$ 处的斜率 $\partial Q/\partial a=2$，说明稍微向右多推一点，预期评分会提高。过山车的 $a=\tanh z$，所以 $\partial a/\partial z=1-0.40^2=0.84$。把负号和两段导数乘起来，得到 $\partial L_\mu/\partial z=-2\times0.84=-1.68$。这个负梯度给 Actor 一个增大原始输出 $z$ 的信号。如果评分斜率为负，推动的方向就会相反。

<br>

### 7. 在代码里观察一次真实更新

固定摆杆状态为 `[1, 0, 0]`（杆直立、静止），用种子 42 初始化网络。更新前连续调用三次 `act(state, explore=False)`，三次都得到 `0.00310111`。打开探索，把第一次加噪声的扭矩实际交给环境，再用这一条经验调用 `Agent.update`，即可对照三个变量的实际值。

| 回放动作 `actions` | 下一状态的目标动作 `next_actions` | 原状态的当前动作 `policy_actions` |
| ---: | ---: | ---: |
| −0.09049073 | 0.00310725 | 0.00310111 |

在最后一列的扭矩处，实测评分对动作的斜率为正（$\partial Q/\partial a\approx0.00011168$）。一次 Adam 更新后，把**原状态**再送入 Actor，扭矩变成了 `0.07820382`。变化来自 Actor 权重已经更新。这次为观察梯度只用一条经验，正式训练每批使用 128 条。

<br>

## 运行实验

在仓库根目录执行以下命令。每个环境单独训练一套网络。

```bash
cd Reinforcement-learning/09.DDPG
python -m pip install -r requirements.txt
python main.py
python main.py MountainCarContinuous-v0
python main.py InvertedPendulum-v5
```

`python main.py` 使用配置中的默认环境 `Pendulum-v1`。`run/configs.json` 保存公共参数，`environments` 下的同名条目覆盖该任务的设置。随机热身先收集经验。热身结束且回放池能提供一批样本后，每一步环境交互采样 128 条经验，策略与评分网络的优化器各更新一次。[配置文件](../run/configs.json) · [训练代码](../../continuous_control.py)

| 环境 | 训练轮数 | 随机热身 | 两层隐藏宽度 / 探索噪声 $\sigma$ | 输入与动作 |
| --- | ---: | ---: | --- | --- |
| 摆杆 | 100 | 5 轮 | 128、128 / 0.15 | 原始状态，每步重抽热身动作 |
| 过山车 | 100 | 10 轮 | 128、128 / 0.15 | 位置和速度分别按环境边界线性缩放到 $[-1,1]$。热身时，同一随机动作连续使用至多 40 步，帮助小车积累动量 |
| 小车倒立摆 | 400 | 100 轮 | 16、16 / 0.25 | 原始状态，每步重抽热身动作 |

每项使用单线程 CPU、训练种子 42，以及固定学习率 0.003 的 Adam。$\gamma=0.99$，$\tau=0.005$。训练和评估均使用原环境的奖励。倒立摆的探索噪声标准差为 $3\times0.25=0.75$。每项在训练前后各评估 30 轮，关闭探索，使用相同的独立起点（重置种子 30000–30029）。

<br>

## 实验结果

| 环境与记录 | 训练前平均回报 ± 标准差 | 训练后平均回报 ± 标准差 | 交互步数 | 参数更新轮数 |
| --- | ---: | ---: | ---: | ---: |
| [摆杆](../output/results.json) | -1171.64 ± 335.90 | -132.87 ± 76.26 | 20,000 | 19,000 |
| [过山车](../output/MountainCarContinuous-v0/results.json) | -0.000374 ± 0.000003 | 92.15 ± 0.17 | 18,688 | 14,206 |
| [小车倒立摆](../output/InvertedPendulum-v5/results.json) | 25.20 ± 4.45 | 32.33 ± 0.47 | 7,487 | 6,891 |

- 摆杆的回报在 30 个起点上都提高了。这里 0 是单轮可达到的最高回报。
- 过山车到顶次数从 **0/30** 增至 **30/30**。初始策略几乎不推车，累计扣分很少，也没有爬到终点。训练后平均每轮用 78.87 步到顶。
- 小车倒立摆的平均单轮步数从 **26.20** 变为 **33.33**，训练前后，站满 1,000 步的次数均为 **0/30**。摔倒的最后一步奖励为 0，因此步数可能比回报多 1。

倒立摆的早期配置训练 200 轮，每层宽 128，探索噪声系数为 0.15。前 5 轮随机热身只收集了 29 步，最后 20 轮的训练回报都为 2。根据这条训练曲线，最终配置同时延长了热身和训练、缩小了网络，并增加了探索噪声。

图左是探索时的逐轮回报和 10 轮滑动均值，图右比较同一个起点在训练前后的回报。表中标准差反映这 30 个起点之间的差异。

| 摆杆 | 过山车 | 小车倒立摆 |
| :---: | :---: | :---: |
| [![摆杆训练与评估](../output/training.png)](../output/training.png) | [![过山车训练与评估](../output/MountainCarContinuous-v0/training.png)](../output/MountainCarContinuous-v0/training.png) | [![倒立摆训练与评估](../output/InvertedPendulum-v5/training.png)](../output/InvertedPendulum-v5/training.png) |

