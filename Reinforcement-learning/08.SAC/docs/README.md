# SAC · 连续控制
中文 | [English](README.en.md)

SAC（Soft Actor-Critic）在三个环境里分别训练一个策略。每一步，策略根据观测选择施力方向和力度。两个 Q 网络估计这一步对未来回报的影响，策略利用它们的评分改进下一次选择。

<br>

## 目录

```text
08.SAC
├── main.py             # 实验入口
├── requirements.txt    # 运行依赖
├── run
│   ├── agent.py        # 随机策略、双 Q 网络与参数更新
│   └── configs.json    # 环境、训练和评估参数
└── output              # 各环境的逐轮记录和结果图
```

SAC 和 DDPG 共用环境交互、经验回放、评估和绘图代码。[训练代码](../../continuous_control.py)

<br>

## 三个环境怎样计分

$s$ 是环境当前给策略的观测，$a$ 是策略送给环境的动作，$r$ 是做完这一步得到的奖励。代码里分别叫 `state`、`action` 和 `reward`。下表用 $a\in[-2,2]$ 这样的写法表示动作的取值范围。

| 环境与任务 | 策略读取的状态 | 策略输出的动作 | 原环境怎样给分 |
| --- | --- | --- | --- |
| [Pendulum-v1](https://gymnasium.farama.org/environments/classic_control/pendulum/) · 把摆杆摆起来 | 角度的余弦、正弦和角速度 | 关节扭矩 $a\in[-2,2]$ | 每步按偏离直立的角度、角速度和扭矩扣分，200 步结束。 |
| [MountainCarContinuous-v0](https://gymnasium.farama.org/environments/classic_control/mountain_car_continuous/) · 让小车冲上右坡 | 小车位置 $x$、速度 $v$ | 油门 $a\in[-1,1]$ | 每步扣 $0.1a^2$，到达右坡目标另加 100 分，最多 999 步。 |
| [InvertedPendulum-v5](https://gymnasium.farama.org/environments/mujoco/inverted_pendulum/) · 移动小车托住直杆 | 小车位置、杆角、小车速度、杆角速度 | 小车水平推力 $a\in[-3,3]$ | 杆保持健康，每步得 1 分。倾角超过 0.2 弧度会终止，最多 1,000 步。 |

摆杆的标准单步奖励为 $r=-\left(\theta^2+0.1\dot\theta^2+0.001a^2\right)$，其中 $\theta$ 是相对直立方向的角度，按弧度折回 $[-\pi,\pi]$，$\pi$ 是圆周率。$\dot\theta$ 中的点表示角速度，也就是角度每秒改变多少。回报越接近 0，表示一整轮累计受到的惩罚越小。倒立摆从接近竖直的位置开始，每走完健康的一步就得 1 分。如果第 $T$ 步失稳，这一步得 0 分，整轮回报是 $T-1$。如果保持到 1,000 步上限，整轮回报是 1,000。

过山车要先积累速度，再借惯性上坡。下标 $t$ 是当前时间步，$t+1$ 是下一步。$x_t$、$v_t$ 和 $a_t$ 分别是这一刻的位置、速度和油门。在速度与位置的边界以内，环境先算新速度，再用它更新位置。

$$
v_{t+1}=v_t+0.0015a_t-0.0025\cos(3x_t),\qquad x_{t+1}=x_t+v_{t+1}.
$$

例如 $x_t=-0.2$ 时，即使用最大向右油门，速度增量也只有 $0.0015-0.0025\cos(-0.6)\approx-0.00056$。小车得靠前面几步积累的速度冲过这一段。若一直停在谷底，只要少用油门，回报也可能接近 0。因此过山车的实验结果同时报告到顶次数。

<br>

## SAC 怎样学习

### 1. 从状态得到带上下限的动作

策略网络 `Actor.forward` 输出两个数，分别是高斯分布的均值 $\mu_\phi(s)$ 和对数标准差 $\ell_\phi(s)$。下标 $\phi$ 表示策略网络当前的权重，括号里的 $s$ 是输入。$\mu_\phi(s)$ 对应 `mean`，给出采样中心。$\ell_\phi(s)$ 对应 `log_std`。代码先将它限制在 $[-5,2]$，再用指数运算 $\sigma=e^\ell$（`log_std.exp()`）还原标准差。$\sigma$ 越大，采样通常偏离中心越远。

这里的 $u$ 是**压缩前的动作**，代码里叫 `raw`。$\varepsilon\sim\mathcal N(0,1)$ 读作「从均值为 0、标准差为 1 的正态分布抽一次噪声」，这次抽到的数就是 $\varepsilon$（`noise`）。给定状态 $s$，策略从高斯分布里抽一个数作为 $u$，它可以取任意实数。$\tanh$ 把这个数压进 $(-1,1)$。再乘以动作区间的半宽 $c$（`scale`），加上区间中点 $b$（`center`），就得到环境执行的动作 $a$。

以摆杆为例，假设均值 $\mu=0$、标准差 $\sigma=1$，这次抽到的噪声 $\varepsilon=0.5$。先算出 $u=0+1\times0.5=0.5$。摆杆允许的扭矩是 $[-2,2]$，所以它实际收到 $a=2\tanh(0.5)\approx0.9242$。

$$
\varepsilon\sim\mathcal N(0,1),\qquad
u=\mu_\phi(s)+\sigma_\phi(s)\varepsilon,\qquad
a=b+c\tanh u .
$$

```python
mean, log_std = self(observations)
noise = torch.randn_like(mean)
raw = mean + log_std.exp() * noise
```

`noise` 是 $\varepsilon$，`log_std.exp()` 是 $\sigma$。第三行算出的 `raw` 就是这次采样的 $u$。

```python
return self.center + self.scale * raw.tanh()
```

对摆杆而言，`center` 是 0，`scale` 是 2。训练时，给定这次抽到的噪声，`raw` 仍由 `mean` 和 `log_std` 决定。这样梯度能沿着采样动作回到策略网络，这叫**重参数化**。评估时直接把 `mean` 传给 `squash`。 [`squash`](../run/agent.py#L52) · [`sample`](../run/agent.py#L57) · [`act`](../run/agent.py#L103)

<br>

### 2. 为什么对数概率密度要修正

$\pi_\phi$ 是权重为 $\phi$ 的策略，$\pi_\phi(a\mid s)$ 表示给定状态 $s$ 时，策略在动作 $a$ 处的概率密度。竖线 $\mid$ 读作「给定」。把 $a$ 换成一个点，$\pi_\phi(\cdot\mid s)$ 就表示这个状态下的整个动作分布。

熵 $\mathcal H$ 衡量这个分布有多分散。公式 $\mathcal H(\pi_\phi(\cdot\mid s))=-\mathbb E_{a\sim\pi_\phi(\cdot\mid s)}[\log\pi_\phi(a\mid s)]$ 表示在固定状态下，按策略反复抽动作，把每次得到的负对数密度取平均。$\mathbb E$ 表示这样的期望，$\log$ 是自然对数，代码中的 `log_prob` 是其中一次抽样的对数密度。把高斯样本通过 $\tanh$ 压进动作区间后，靠近边界的一段会被压得更窄。同样的概率落进更小的区间，密度会改变。

对于这三个一维动作，变换的导数为 $\mathrm da/\mathrm du=c(1-\tanh^2u)$。这个导数描述 $u$ 在当前值附近变一点时，$a$ 跟着变多少。下面高斯公式里 $2\pi$ 的 $\pi$ 是圆周率（`math.pi`），带参数的 $\pi_\phi(a\mid s)$ 才表示策略密度。

$$
\log\pi_\phi(a\mid s)=
\underbrace{-\tfrac12(\varepsilon^2+\log(2\pi))-\log\sigma}_{\text{压缩前的高斯对数密度}}
-\log c-\log(1-\tanh^2u).
$$

```python
log_prob = -0.5 * (noise.square() + math.log(2 * math.pi)) - log_std
log_tanh_derivative = 2 * (math.log(2) - raw - F.softplus(-2 * raw))
log_prob = log_prob - log_tanh_derivative - self.scale.log()
return self.squash(raw), log_prob.sum(dim=-1, keepdim=True)
```

第一行算压缩前的高斯对数密度。第三行减去公式里的两项修正。最后一行返回动作和它的对数密度。`keepdim=True` 让每条经验都保留一个数，因此 128 条经验对应形状 `(128, 1)` 的 `log_prob`。

代码用 `log_tanh_derivative` 计算 $\log(1-\tanh^2 u)$，以免 $\tanh u$ 接近 $\pm1$ 时丢失精度。计算训练损失时，$\alpha$ 是熵项的权重，代码中的 `self.alpha` 固定为 0.2。$\alpha$ 越大，策略保留多种动作的动力越强。

把策略连续用在环境里，就得到一条轨迹。$J(\phi)$ 是这套策略的训练目标，越大越好。第 $t$ 步，策略看到 $s_t$，做出 $a_t$，得到环境奖励 $r_t$，再加上探索项 $-\alpha\log\pi_\phi(a_t\mid s_t)$。

$\sum_{t\ge0}$ 把各步加起来，$\gamma^t$ 给越远的奖励越小的权重。这里 $\gamma=0.99$（`self.gamma`），下一步的 1 分折成 0.99 分。外层的 $\mathbb E_{\pi_\phi}$ 表示对这套策略可能走出的轨迹取平均。图表里的评估回报只统计环境奖励。

$$
J(\phi)=\mathbb E_{\pi_\phi}\!\left[\sum_{t\ge0}\gamma^t\big(r_t-\alpha\log\pi_\phi(a_t\mid s_t)\big)\right].
$$

训练循环把 `env.step(action)` 给出的 `reward` 存入回放池。上式的长期目标通过下面的 `target` 和 `actor_loss` 逐批学习。 [训练循环](../../continuous_control.py)

<br>

### 3. 两个 Q 网络各自拟合同一个目标

训练循环随机抽取一批曾经走过的转移 $(s,a,r,s',d)$，交给 `Agent.update`。$r$ 是传入回放池的一步训练奖励，$d=1$ 表示环境真正终止。撇号 ′ 表示下一步。$s'$ 是这次动作之后的观测（`next_states`），$a'$ 是策略在 $s'$ 下新抽的动作（`next_actions`）。

$Q_i(s,a)$ 是第 $i$ 个评分网络对状态和动作的估值，估计先做这个动作、随后按策略行动能得到的折扣回报，含后续的熵奖励。上横线 $\bar Q_i$ 表示它更新较慢的目标副本。$\min_{i=1,2}$ 就是比较两个副本（`self.targets[0]` 和 `self.targets[1]`），取较小的分数，用来算当前样本的目标 $y$（`target`）。

$$
y=r+\gamma(1-d)\big[\min_{i=1,2}\bar Q_i(s',a')
                      -\alpha\log\pi_\phi(a'\mid s')\big].
$$

```python
states, actions, rewards, next_states, terminated = batch
with torch.no_grad():
    next_actions, next_log_prob = self.actor.sample(next_states)
    next_inputs = torch.cat((next_states, next_actions), dim=-1)
    next_q = torch.minimum(self.targets[0](next_inputs), self.targets[1](next_inputs))
    target = rewards + self.gamma * (1 - terminated) * (next_q - self.alpha * next_log_prob)
```

`states`、`actions` 是当时的状态和实际做过的动作。算 $y$ 时看的是下一步，所以 `sample` 读入 `next_states`。`next_inputs` 把下一状态和刚抽到的动作拼成一行，让两份目标网络给同一个动作打分。`next_q` 是较小的分数，`next_log_prob` 是该动作的对数密度。每条经验最终各有一个 `target`。

取两个分数中的较小值，可以减轻某个网络偶然高估带来的影响。若到达山顶或倒立杆失稳，$d=1$，目标只剩 $r$。若只达到时间上限，训练循环结束本轮并重置环境，转移本身保留 $d=0$，继续估计下一状态的价值。

$L_Q$ 是评分网络的损失（`critic_loss`），衡量打分与目标之间的差距。一批有 $B$ 条经验，这里 $B=128$。下标 $j$ 指这一批里的第几条，$s_j,a_j$ 是该条记录的状态和动作，$y_j$ 是它的目标。内层求和把两个网络各自的平方误差相加，外层对 $B$ 条经验取平均。

$$
L_Q=\frac{1}{B}\sum_{j=1}^B\sum_{i=1}^2\big(Q_i(s_j,a_j)-y_j\big)^2 .
$$

```python
inputs = torch.cat((states, actions), dim=-1)
critic_loss = F.mse_loss(self.critics[0](inputs), target) + F.mse_loss(self.critics[1](inputs), target)
self.critic_optimizer.zero_grad()
critic_loss.backward()
self.critic_optimizer.step()
```

这里换回当时实际执行的 `actions`。每个 `F.mse_loss` 对应公式中一个 Q 网络在整批经验上的平均平方误差。`no_grad()` 让 `target` 在这一步充当固定的答案。`backward()` 计算两个在线 Q 网络的梯度，`critic_optimizer.step()` 按梯度调整它们的参数。 [`update`](../run/agent.py#L114)

<br>

### 4. 用评分改进策略，再更新目标网络

$L_\pi$ 是策略损失（`actor_loss`）。在这个公式里，对每个状态 $s_j$ 都重新抽一个噪声 $\varepsilon_j$，算出新动作 $a_j^{\mathrm{new}}$（`policy_actions`）。评分越高，损失越小，熵项则鼓励策略保留探索机会。

$$
L_\pi=\frac1B\sum_{j=1}^B
\left[\alpha\log\pi_\phi(a_j^{\mathrm{new}}\mid s_j)-\min_i Q_i(s_j,a_j^{\mathrm{new}})\right],
\qquad a_j^{\mathrm{new}}=b+c\tanh\big(\mu_\phi(s_j)+\sigma_\phi(s_j)\varepsilon_j\big).
$$

```python
self.critics.requires_grad_(False)
policy_actions, log_prob = self.actor.sample(states)
policy_inputs = torch.cat((states, policy_actions), dim=-1)
policy_q = torch.minimum(self.critics[0](policy_inputs), self.critics[1](policy_inputs))
actor_loss = (self.alpha * log_prob - policy_q).mean()
self.actor_optimizer.zero_grad()
actor_loss.backward()
self.actor_optimizer.step()
```

`policy_actions` 是当前策略在 `states` 上新抽的动作。`policy_q` 是这批动作的较低评分，`log_prob` 来自同一次采样。`.mean()` 对应公式里的批量平均。`actor_loss.backward()` 把梯度沿 `policy_q → policy_actions → actor` 传回去，同时计算对数密度项的梯度。`actor_optimizer.step()` 随后调整策略。

`requires_grad_(False)` 在这一步固定 Q 网络的权重，评分对动作仍可求导。更新完成后，两份目标网络各向对应的在线 Q 网络靠近。$\psi_i$ 是第 $i$ 个在线 Q 网络的参数（`online_param`），$\bar\psi_i$ 是目标副本的参数（`target_param`）。箭头 $\leftarrow$ 表示把右边算出的新值写回左边。更新比例 $\tau=0.005$（`self.tau`），表示每次移动剩余差距的 0.5%。

$$
\bar\psi_i\leftarrow(1-\tau)\bar\psi_i+\tau\psi_i,\qquad i=1,2 .
$$

```python
target_param.lerp_(online_param, self.tau)
```

例如，目标权重是 4，在线权重是 6。`lerp_` 把目标权重改成 $4+0.005(6-4)=4.01$。两份目标 Q 网络的每个参数都这样更新。

[算法代码](../run/agent.py) · [SAC 原论文](https://proceedings.mlr.press/v80/haarnoja18b.html) · [双目标 Q 网络版本](https://arxiv.org/abs/1812.05905)

<br>

### 5. 手算一条摆杆经验

假设这一步的奖励是 $r=-1$，摆杆还在继续运动。下一状态的策略输出 $\mu=0,\sigma=1$，这次抽到 $\varepsilon=0.5$。以下数字用于说明一次更新。

| 对应代码 | 代入数值 | 得到的结果 |
| --- | --- | ---: |
| `Actor.sample` | $u=0+1\times0.5$，$a'=2\tanh(0.5)$ | $a'\approx0.9242$ |
| `next_log_prob` | 高斯对数密度 $-1.0439$，再减 $\log[2(1-\tanh^2(0.5))]$ | $-1.4969$ |
| `target` | 两个目标 Q 值假设为 $-3,-2$，采用 $\gamma=0.99,\alpha=0.2$，计算 $-1+0.99[-3-0.2(-1.4969)]$ | $y\approx-3.6736$ |
| `critic_loss` | 当前两个 Q 值假设为 $-3.5,-3$，两项平方误差相加 | $0.4839$ |

两个在线估值都高于目标。这条样本产生的梯度会推动拟合值向下调整。真实训练对一批样本同时求梯度。

<br>

## 运行实验

在仓库根目录进入 SAC 文件夹并安装依赖，倒立摆使用 MuJoCo。下面三条训练命令分别启动一次独立实验。

```bash
cd Reinforcement-learning/08.SAC
python -m pip install -r requirements.txt
python main.py
python main.py MountainCarContinuous-v0
python main.py InvertedPendulum-v5
```

`run/configs.json` 中的 `env_id` 选择默认环境，目前是 `Pendulum-v1`。命令行的环境名只对当次运行生效。`environments` 保存各任务的单独设置。[配置文件](../run/configs.json)

| 环境 | 训练轮数 | 预热怎样选动作 |
| --- | ---: | --- |
| Pendulum-v1 | 100 | 前 5 轮每步均匀采样。 |
| MountainCarContinuous-v0 | 100 | 前 10 轮均匀采样，每次连续使用同一油门最多 40 步。随后策略每步选一次动作。 |
| InvertedPendulum-v5 | 200 | 前 5 轮每步均匀采样。 |

过山车的位置与速度尺度差别较大。训练和评估都按环境给出的上下界，把网络输入换算为 $\tilde x=(x+0.3)/0.9,\;\tilde v=v/0.07$。波浪号表示换算后的值，$\tilde x,\tilde v$ 就是网络读到的位置和速度。三个任务均使用环境的原始奖励。

训练使用单线程 CPU、训练种子 42。预热结束且回放池至少有 128 条记录后，每走一步就均匀抽取 128 条经验做一轮更新。两个隐藏层各有 128 个单元，Adam 学习率固定为 0.003，$\gamma=0.99$、$\tau=0.005$、$\alpha=0.2$。训练前后都使用确定性策略，在种子 30000–30029 对应的同一组 30 个起点评估。

<br>

## 实验结果

表中“平均回报 ± 标准差”的前一个数是 30 个起点的平均分，后一个数说明这些起点的得分有多分散。每轮参数更新包含一次双 Q 优化器更新和一次策略优化器更新。点击环境名可查看逐轮记录。

| 环境 | 训练轮数 | 交互步数 / 更新轮数 | 训练前平均回报 ± 标准差 | 训练后平均回报 ± 标准差 |
| --- | ---: | ---: | ---: | ---: |
| [Pendulum-v1](../output/results.json) | 100 | 20,000 / 19,000 | -1315.32 ± 164.89 | -130.36 ± 75.11 |
| [MountainCarContinuous-v0](../output/MountainCarContinuous-v0/results.json) | 100 | 21,634 / 17,152 | -0.50 ± 0.02 | 94.53 ± 0.26 |
| [InvertedPendulum-v5](../output/InvertedPendulum-v5/results.json) | 200 | 72,198 / 72,071 | 13.20 ± 0.75 | 36.37 ± 0.55 |

- **摆杆**　训练后，30 个起点的回报都提高了。平均回报从 −1315.32 提高到 −130.36。
- **过山车**　训练前，30 次评估全部在 999 步超时。预热时已有 9/10 轮到顶，回放池中积累了含目标奖励的转移。最终策略在 30/30 个起点到顶，平均用 71.90 步。
- **倒立摆**　平均回合长度从 14.20 步增至 37.37 步。训练中第 131–140 轮的平均回报曾达到 1,000，第 191–200 轮降至 42.1。用第 200 轮结束时的策略评估，30 个起点全部失稳，跑满 1,000 步的次数为 0/30。

每张图左侧是训练回报及最近 10 轮的均值，右侧比较同一起点在训练前后的评估回报。点击图片可放大。

| 摆杆 | 过山车 | 倒立摆 |
| :---: | :---: | :---: |
| [![摆杆训练与评估](../output/training.png)](../output/training.png) | [![过山车训练与评估](../output/MountainCarContinuous-v0/training.png)](../output/MountainCarContinuous-v0/training.png) | [![倒立摆训练与评估](../output/InvertedPendulum-v5/training.png)](../output/InvertedPendulum-v5/training.png) |
