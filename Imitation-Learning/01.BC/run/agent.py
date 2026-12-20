import torch
from torch import nn


class Agent(nn.Module):
    """根据小车位置和目标位置预测一步动作。"""

    def __init__(self, config):
        super().__init__()
        width = config["hidden_size"]
        self.policy = nn.Sequential(
            nn.Linear(4, width),
            nn.ReLU(),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, 2),
            nn.Tanh(),
        )

    def loss(self, states, actions, valid):
        # 对每个状态拟合专家在这一步执行的二维动作。
        return nn.functional.l1_loss(self.policy(states), actions[:, 0])

    @torch.no_grad()
    def predict(self, states):
        # 加上长度为 1 的时间维，与实验入口的动作块接口对齐。
        return self.policy(states).unsqueeze(1)
