# 导入复制工具，用来创建目标网络。
from copy import deepcopy
# 导入对数和圆周率，计算高斯概率密度。
import math

# 导入 PyTorch 的张量运算。
import torch
# 导入网络层。
from torch import nn
# 导入均方误差和数值稳定的 softplus 函数。
from torch.nn import functional as F


# 用两层 ReLU 网络处理状态特征或状态与动作的组合。
def mlp(input_size, hidden_size, output_size):
    # 按顺序连接隐藏层和输出层。
    return nn.Sequential(
        # 第一层提取输入特征。
        nn.Linear(input_size, hidden_size), nn.ReLU(),
        # 第二层组合这些特征。
        nn.Linear(hidden_size, hidden_size), nn.ReLU(),
        # 输出层给出策略参数或 Q 值。
        nn.Linear(hidden_size, output_size),
    )


# 策略网络为每个动作维度学习高斯分布。
class Actor(nn.Module):
    # 根据环境的状态维度和动作上下界创建策略。
    def __init__(self, observation_size, action_low, action_high, hidden_size):
        # 初始化网络基类。
        super().__init__()
        # 将动作下界转成浮点张量。
        low = torch.as_tensor(action_low, dtype=torch.float32)
        # 将动作上界转成浮点张量。
        high = torch.as_tensor(action_high, dtype=torch.float32)
        # 保存每一维动作的缩放系数。
        self.register_buffer("scale", (high - low) / 2)
        # 保存每一维动作的中心。
        self.register_buffer("center", (high + low) / 2)
        # 用同一个网络输出均值和对数标准差。
        self.network = mlp(observation_size, hidden_size, 2 * low.numel())

    # 从状态计算高斯分布的参数。
    def forward(self, observations):
        # 将输出沿最后一维分成均值和对数标准差。
        mean, log_std = self.network(observations).chunk(2, dim=-1)
        # 限制标准差的范围，让训练保持数值稳定。
        return mean, log_std.clamp(-5, 2)

    # 将任意实数变换到环境允许的动作范围。
    def squash(self, raw):
        # 先用 tanh 压缩，再缩放和平移。
        return self.center + self.scale * raw.tanh()

    # 采样一个可反传的动作，并计算该动作的对数概率密度。
    def sample(self, observations):
        # 计算当前策略的均值和对数标准差。
        mean, log_std = self(observations)
        # 为每个样本的每个动作维度抽取独立标准高斯噪声。
        noise = torch.randn_like(mean)
        # 通过重参数化得到压缩前的动作。
        raw = mean + log_std.exp() * noise
        # 计算压缩前各动作维度的高斯对数密度。
        log_prob = -0.5 * (noise.square() + math.log(2 * math.pi)) - log_std
        # 稳定地计算 log(1 - tanh(raw)²)，修正 tanh 变换引起的密度变化。
        log_tanh_derivative = 2 * (math.log(2) - raw - F.softplus(-2 * raw))
        # 将动作范围缩放的影响也计入对数密度。
        log_prob = log_prob - log_tanh_derivative - self.scale.log()
        # 各维度独立，因此对数密度求和得到联合对数密度。
        return self.squash(raw), log_prob.sum(dim=-1, keepdim=True)


# SAC 同时训练一个随机策略和两个独立的 Q 网络。
class Agent:
    # 读取配置并初始化策略和价值网络。
    def __init__(self, observation_size, action_low, action_high, config):
        # 创建随机策略。
        self.actor = Actor(observation_size, action_low, action_high, config["hidden_size"])
        # 每个 Q 网络的输入是状态与动作的拼接。
        critic_input_size = observation_size + self.actor.scale.numel()
        # 创建两个独立初始化的 Q 网络，各输出一个标量。
        self.critics = nn.ModuleList(
            # 两个估计值在构造目标时取较小者。
            mlp(critic_input_size, config["hidden_size"], 1) for _ in range(2)
        )
        # 复制 Q 网络作为目标网络，只通过软更新改变参数。
        self.targets = deepcopy(self.critics).requires_grad_(False)
        # 为策略设置固定学习率的 Adam 优化器。
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config["learning_rate"])
        # 用另一个 Adam 优化器更新两个 Q 网络。
        self.critic_optimizer = torch.optim.Adam(self.critics.parameters(), lr=config["learning_rate"])
        # 保存未来回报的折扣系数。
        self.gamma = config["gamma"]
        # 保存目标网络向在线网络靠拢的比例。
        self.tau = config["tau"]
        # 保存熵项的固定权重。
        self.alpha = config["alpha"]

    # 与环境交互时无需计算梯度。
    @torch.no_grad()
    # 训练时随机采样，评估时选用压缩后的均值。
    def act(self, observation, explore):
        # 将环境状态转成浮点张量。
        state = torch.as_tensor(observation, dtype=torch.float32)
        # 获得压缩前高斯分布的参数。
        mean, log_std = self.actor(state)
        # 探索时向均值加上按标准差缩放的噪声。
        raw = mean + log_std.exp() * torch.randn_like(mean) if explore else mean
        # 映射到允许的动作范围并转为环境需要的 NumPy 数组。
        return self.actor.squash(raw).numpy()

    # 用一批经验依次更新 Q 网络、策略和目标网络。
    def update(self, batch):
        # 解包当前状态、动作、奖励、下一状态和真正终止的标志。
        states, actions, rewards, next_states, terminated = batch
        # 计算目标时关闭梯度记录。
        with torch.no_grad():
            # 从当前策略采样下一步的动作。
            next_actions, next_log_prob = self.actor.sample(next_states)
            # 拼接下一状态和动作，作为目标 Q 网络的输入。
            next_inputs = torch.cat((next_states, next_actions), dim=-1)
            # 取两个目标 Q 值中较小的一个，减轻高估。
            next_q = torch.minimum(self.targets[0](next_inputs), self.targets[1](next_inputs))
            # 时间上限截断的样本仍使用下一状态估计，真正终止时停止累积。
            target = rewards + self.gamma * (1 - terminated) * (next_q - self.alpha * next_log_prob)
        # 拼接实际采集的状态和动作。
        inputs = torch.cat((states, actions), dim=-1)
        # 两个在线 Q 网络分别拟合同一个目标。
        critic_loss = F.mse_loss(self.critics[0](inputs), target) + F.mse_loss(self.critics[1](inputs), target)
        # 清除上一次计算留下的 Q 网络梯度。
        self.critic_optimizer.zero_grad()
        # 对两个 Q 网络求梯度。
        critic_loss.backward()
        # 更新两个 Q 网络的参数。
        self.critic_optimizer.step()

        # 固定 Q 网络参数，同时允许梯度通过动作回到策略。
        self.critics.requires_grad_(False)
        # 从当前状态重新采样动作，供策略更新使用。
        policy_actions, log_prob = self.actor.sample(states)
        # 将当前状态与策略采样的动作拼接。
        policy_inputs = torch.cat((states, policy_actions), dim=-1)
        # 用两个在线 Q 值的较小者评价新动作。
        policy_q = torch.minimum(self.critics[0](policy_inputs), self.critics[1](policy_inputs))
        # 最小化熵项与负 Q 值之和，兼顾动作多样性和回报。
        actor_loss = (self.alpha * log_prob - policy_q).mean()
        # 清除上一次的策略梯度。
        self.actor_optimizer.zero_grad()
        # 求出策略参数的梯度。
        actor_loss.backward()
        # 更新策略参数。
        self.actor_optimizer.step()
        # 恢复两个 Q 网络的梯度计算。
        self.critics.requires_grad_(True)
        # 移动目标参数时不构建计算图。
        with torch.no_grad():
            # 逐一配对目标参数和在线参数。
            for target_param, online_param in zip(self.targets.parameters(), self.critics.parameters()):
                # 将目标参数向在线参数移动 tau 比例。
                target_param.lerp_(online_param, self.tau)
