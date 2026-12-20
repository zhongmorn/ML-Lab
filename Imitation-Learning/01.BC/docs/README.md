# BC（行为克隆）
中文 | [English](README.en.md)

模仿一套已有的控制规则，让二维小车从随机起点开到指定目标。

<br>

## 目录

```text
01.BC
├── main.py             # 实验入口
├── requirements.txt    # Python 依赖
├── run
│   ├── agent.py        # 动作预测网络与损失
│   └── configs.json    # 训练参数
└── output              # 实验结果
```

BC 和 ACT 共用同一个模拟环境、专家和评估流程。[共用实验代码](../../experiment.py)

<br>

## 输入、输出和示范

输入是观察 $o=(x,y,g_x,g_y)$。前两个数是当前位置 $p=(x,y)$，后两个是目标位置 $g=(g_x,g_y)$。输出是动作 $a=(a_x,a_y)$，每个分量都在 $[-1,1]$。环境把两个分量乘以 $0.15$ 作为本步位移，并把新位置限制在场地内。

专家比较当前位置和目标位置，算出 $a^*=\operatorname{clip}((g-p)/0.15,-1,1)$。$\operatorname{clip}$ 对两个方向分别截断，离得远就用最大步幅，离得近就用更小的步幅停到目标上。演示轨迹记录每一步的观察和专家动作，组成训练样本 $(o,a^*)$。

<br>

## 怎样模仿专家

全连接网络读入四个数，经过两层带 ReLU 的隐藏层，输出两个数。最后的 $\tanh$ 把输出压到动作范围里。设模型输出为 $\hat a$，专家动作是 $a^*$。每条样本的损失是两个动作分量的平均绝对误差。

$$
\hat a=\tanh(f_\theta(o)),\qquad
L=\frac{|\hat a_x-a_x^*|+|\hat a_y-a_y^*|}{2}.
$$

$f_\theta$ 是最后一层 `tanh` 之前的网络，$\theta$ 是它的参数。代码里的 `self.policy(states)` 给出 $\hat a$，`actions[:, 0]` 取每条示范的第一个动作，也就是 $a^*$。`l1_loss` 对一批样本的误差取平均。

```python
return nn.functional.l1_loss(self.policy(states), actions[:, 0])
```

运行时，`predict` 根据 `states` 给出动作。每执行一步就读取新位置，再预测一步。[策略代码](../run/agent.py) · [ACT 动作块预测](../../02.ACT/docs/README.md)

<br>

## 运行实验

从仓库根目录执行。

```bash
python -m pip install -r Imitation-Learning/01.BC/requirements.txt
python Imitation-Learning/01.BC/main.py
```

默认用 CPU 训练 20 轮。训练用 128 条专家轨迹，验证用另外 32 条。评估时让策略自己控制小车，在 32 组独立的起点和目标上各运行一轮。24 步内到达目标半径 $0.04$ 内算成功。[训练配置](../run/configs.json)

<br>

## 实验结果

| 训练前到达 | 训练后到达 | 第 20 轮验证首步 MAE | 训练后平均终点距离 |
| ---: | ---: | ---: | ---: |
| 0/32 | 23/32（71.9%） | 0.1344 | 0.0417 |

验证首步 MAE 衡量模型在留出的专家状态上预测一步有多准。评估时小车每走一步就根据新位置重新预测。右图是 32 组评估中的前 4 条轨迹，阴影标出目标半径。[完整指标](../output/results.json)

| 损失曲线与到达轨迹 |
| :---: |
| ![训练、验证和目标到达结果](../output/training.png) |
