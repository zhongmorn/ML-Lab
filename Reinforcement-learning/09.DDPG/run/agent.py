# 复制网络，得到独立的目标网络。
from copy import deepcopy

# 导入张量运算与自动求导。
import torch
# 导入神经网络层和损失函数。
from torch import nn


# 构造两层隐藏层的全连接网络，供策略和值函数使用。
def make_network(input_size, hidden_size, output_size):
    # 创建第一层，读取状态或状态与动作。
    first = nn.Linear(input_size, hidden_size)
    # 创建第二层，组合第一层提取的特征。
    second = nn.Linear(hidden_size, hidden_size)
    # 将隐藏层映射到动作或一个 Q 值。
    output = nn.Linear(hidden_size, output_size)
    # 让初始输出接近零，避免策略一开始就打到动作边界。
    nn.init.uniform_(output.weight, -0.003, 0.003)
    # 同样用小值初始化输出偏置。
    nn.init.uniform_(output.bias, -0.003, 0.003)
    # 在两层隐藏层之后分别使用 ReLU。
    return nn.Sequential(first, nn.ReLU(), second, nn.ReLU(), output)


# DDPG 用一个策略网络选择动作，用一个价值网络给动作打分。
class Agent:
    # 使用环境给出的状态维度和动作范围初始化模型。
    def __init__(self, observation_size, action_low, action_high, config):
        # 保存每个动作分量的下限。
        self.low = torch.as_tensor(action_low, dtype=torch.float32)
        # 保存每个动作分量的上限。
        self.high = torch.as_tensor(action_high, dtype=torch.float32)
        # 动作区间的一半用于缩放策略输出和探索噪声。
        self.scale = (self.high - self.low) / 2
        # 动作区间的中心用于平移动作。
        self.center = (self.high + self.low) / 2
        # 读取折扣因子，决定未来奖励的权重。
        self.gamma = config["gamma"]
        # 读取目标网络每次向在线网络靠近的比例。
        self.tau = config["tau"]
        # 读取归一化动作空间中探索噪声的标准差。
        self.exploration_std = config["exploration_std"]
        # 从环境边界得到动作的维度。
        action_size = self.low.numel()
        # Actor 用状态 s 算原始输出 z，随后由 policy_action 得到确定性动作 μθ(s)。
        self.actor = make_network(observation_size, config["hidden_size"], action_size)
        # Critic 把状态 s 和动作 a 拼在一起，预测折扣回报 Qφ(s, a)。
        self.critic = make_network(observation_size + action_size, config["hidden_size"], 1)
        # 目标策略从在线策略的相同参数开始。
        self.target_actor = deepcopy(self.actor).requires_grad_(False)
        # 目标价值网络从在线价值网络的相同参数开始。
        self.target_critic = deepcopy(self.critic).requires_grad_(False)
        # 用固定学习率的 Adam 更新策略。
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config["learning_rate"])
        # 独立的 Adam 更新价值网络。
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=config["learning_rate"])

    # 将给定策略的输出映射到环境允许的动作区间。
    def policy_action(self, policy, observations):
        # 确定性策略 μθ(s) = center + scale × tanh(z)，相同输入和权重给出相同动作。
        return self.center + self.scale * torch.tanh(policy(observations))

    # 与环境交互时无需保留梯度。
    @torch.no_grad()
    # 对单个状态选择一个连续动作。
    def act(self, observation, explore: bool):
        # 将环境给出的状态转成浮点张量。
        state = torch.as_tensor(observation, dtype=torch.float32)
        # 先取在线策略给出的确定性动作。
        action = self.policy_action(self.actor, state)
        # 训练时通过噪声尝试附近的动作。
        if explore:
            # 每个动作分量都加上独立的高斯噪声。
            action = action + torch.randn_like(action) * self.scale * self.exploration_std
        # 裁剪越界动作并转成 Gymnasium 接受的数组。
        return action.clamp(self.low, self.high).numpy()

    # 用一批回放样本更新价值、策略和目标网络。
    def update(self, batch):
        # 分开当前状态、动作、奖励、下一状态和真正的终止标记。
        states, actions, rewards, next_states, terminated = batch
        # 计算估值目标时无需跟踪梯度。
        with torch.no_grad():
            # 下一动作 a′ = 目标 Actor(s′)，由下一状态直接算出。
            next_actions = self.policy_action(self.target_actor, next_states)
            # 把下一状态与对应动作拼接后交给目标价值网络。
            next_q = self.target_critic(torch.cat((next_states, next_actions), dim=-1))
            # 参考分数 y = r + γ(1 − d) × next_q，真正终止时 d = 1。
            target = rewards + self.gamma * (1 - terminated) * next_q
        # 在线 Critic 给回放中真正执行过的动作 a 打分，得到 q = Qφ(s, a)。
        q = self.critic(torch.cat((states, actions), dim=-1))
        # Critic 损失 L_Q 等于这一批 (q − y)² 的平均值。
        critic_loss = nn.functional.mse_loss(q, target)
        # 清除上一次价值更新留下的梯度。
        self.critic_optimizer.zero_grad()
        # 计算价值网络的梯度。
        critic_loss.backward()
        # 沿梯度更新价值网络。
        self.critic_optimizer.step()

        # 固定价值网络权重，同时保留从 Q 值到动作的梯度。
        self.critic.requires_grad_(False)
        # 当前 Actor 对回放里的状态重新算 μθ(s)，这里直接用它自己的推力。
        policy_actions = self.policy_action(self.actor, states)
        # Actor 损失 L_μ = −mean(Qφ(s, μθ(s)))，平均评分越高，损失越小。
        actor_loss = -self.critic(torch.cat((states, policy_actions), dim=-1)).mean()
        # 清除上一次策略更新留下的梯度。
        self.actor_optimizer.zero_grad()
        # 按链式法则，将评分对推力的斜率经由 μθ(s) 传回 Actor 的参数。
        actor_loss.backward()
        # 更新在线策略。
        self.actor_optimizer.step()
        # 恢复价值网络的梯度，供下一批样本使用。
        self.critic.requires_grad_(True)

        # 让目标策略缓慢跟随在线策略。
        self.soft_update(self.target_actor, self.actor)
        # 让目标价值网络缓慢跟随在线价值网络。
        self.soft_update(self.target_critic, self.critic)

    # 平均网络参数时无需计算梯度。
    @torch.no_grad()
    # 将目标参数向对应的在线参数移动一小步。
    def soft_update(self, target, online):
        # 将两个网络中相同位置的参数配对。
        for target_param, online_param in zip(target.parameters(), online.parameters()):
            # 将目标更新为 (1 − τ) × 目标参数 + τ × 在线参数。
            target_param.lerp_(online_param, self.tau)
