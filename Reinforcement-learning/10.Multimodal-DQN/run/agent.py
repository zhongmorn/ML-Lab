from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from run.environment import ACTION_NAMES, GRID_SIZE, VOCABULARY


class QNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        # 在像素网格上给每一行和列分配 [-1, 1] 内的坐标。
        axis = torch.linspace(-1, 1, GRID_SIZE)
        self.register_buffer("rows", axis.view(GRID_SIZE, 1))
        self.register_buffer("columns", axis.view(1, GRID_SIZE))
        # 每个词映射到 8 个数，按原有词序排列。
        self.words = nn.Embedding(len(VOCABULARY), 8)
        self.head = nn.Sequential(
            nn.Linear(6 + 3 * 8, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, len(ACTION_NAMES)),
        )

    def forward(self, images, tokens):
        # 每个颜色通道有一个亮点，由亮点的像素位置读出坐标。
        rows = (images * self.rows).sum(dim=(-2, -1))
        columns = (images * self.columns).sum(dim=(-2, -1))
        red, position, blue = torch.stack((rows, columns), dim=-1).unbind(dim=1)
        image_features = torch.cat((position, red - position, blue - position), dim=1)
        text_features = self.words(tokens.long()).flatten(start_dim=1)
        return self.head(torch.cat((image_features, text_features), dim=1))


class Agent:
    def __init__(self, config):
        self.online = QNetwork()
        self.target = deepcopy(self.online).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=config["learning_rate"])
        self.gamma = config["gamma"]
        self.target_sync_steps = config["target_sync_steps"]
        self.updates = 0

    @torch.no_grad()
    def act(self, observation):
        image, tokens = (torch.from_numpy(item).unsqueeze(0) for item in observation)
        return self.online(image, tokens).argmax(dim=1).item()

    def update(self, batch):
        images, tokens, actions, rewards, next_images, next_tokens, terminated = batch
        # 用回放中实际执行的动作选出它的 Q 值。
        q = self.online(images, tokens).gather(1, actions.long().unsqueeze(1)).squeeze(1)

        # 真正结束时只保留当步奖励，步数截断仍可估计下一状态价值。
        with torch.no_grad():
            next_q = self.target(next_images, next_tokens).max(dim=1).values
            target = rewards + self.gamma * (~terminated) * next_q

        loss = F.smooth_l1_loss(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.target_sync_steps == 0:
            self.target.load_state_dict(self.online.state_dict())
        return loss.item()
