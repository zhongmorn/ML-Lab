import torch
from torch import nn


class Agent(nn.Module):
    """用条件变分自编码器学习专家的动作块。"""

    def __init__(self, config):
        super().__init__()
        width = config["hidden_size"]
        chunk_size = config["chunk_size"]
        self.style_size = 8
        self.kl_weight = config["kl_weight"]

        # 训练时把 [摘要、状态、专家动作] 编成动作风格 z 的高斯分布。
        self.summary = nn.Parameter(torch.zeros(1, 1, width))
        self.posterior_positions = nn.Parameter(torch.randn(1, chunk_size + 2, width) * 0.02)
        self.posterior_state = nn.Linear(4, width)
        self.posterior_action = nn.Linear(2, width)
        self.posterior = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(width, 4, width * 4, dropout=0.0, batch_first=True),
            num_layers=1,
            enable_nested_tensor=False,
        )
        self.style_distribution = nn.Linear(width, 2 * self.style_size)

        # 将当前状态和 z 编成两个条件 token，再用 K 个查询槽预测 K 步动作。
        self.state_token = nn.Linear(4, width)
        self.style_token = nn.Linear(self.style_size, width)
        self.context_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(width, 4, width * 4, dropout=0.0, batch_first=True),
            num_layers=1,
            enable_nested_tensor=False,
        )
        self.action_queries = nn.Parameter(torch.randn(1, chunk_size, width) * 0.02)
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(width, 4, width * 4, dropout=0.0, batch_first=True),
            num_layers=1,
        )
        self.action_head = nn.Linear(width, 2)

    def encode_style(self, states, actions, valid):
        """让摘要 token 读出专家动作块的均值和对数方差。"""
        summary = self.summary.expand(states.size(0), -1, -1)
        state = self.posterior_state(states).unsqueeze(1)
        action_tokens = self.posterior_action(actions)
        tokens = torch.cat((summary, state, action_tokens), dim=1)

        # 轨迹末尾的填充动作对摘要不可见，状态和摘要始终可见。
        always_visible = valid.new_zeros((states.size(0), 2))
        padding = torch.cat((always_visible, ~valid), dim=1)
        encoded = self.posterior(tokens + self.posterior_positions, src_key_padding_mask=padding)
        return self.style_distribution(encoded[:, 0]).chunk(2, dim=-1)

    def decode_actions(self, states, style):
        """给每个未来时刻一个查询槽，一次输出整段动作。"""
        context = torch.stack((self.state_token(states), self.style_token(style)), dim=1)
        memory = self.context_encoder(context)
        queries = self.action_queries.expand(states.size(0), -1, -1)
        return self.action_head(self.decoder(queries, memory)).tanh()

    def loss(self, states, actions, valid):
        # 填充值不参与风格编码或监督。有效动作仍保持原值。
        mask = valid.unsqueeze(-1)
        actions = actions.masked_fill(~mask, 0)
        mean, log_var = self.encode_style(states, actions, valid)
        noise = torch.randn_like(mean)
        style = mean + (0.5 * log_var).exp() * noise
        prediction = self.decode_actions(states, style)

        # 每个有效动作有两个坐标，先平均坐标误差，再平均有效步。
        error = (prediction - actions).abs().mean(dim=-1)
        reconstruction = error.masked_fill(~valid, 0).sum() / valid.sum()
        # 先对潜变量各维的 KL 求和，再对批次取平均。
        kl = 0.5 * (mean.square() + log_var.exp() - 1 - log_var).sum(dim=-1).mean()
        return reconstruction + self.kl_weight * kl

    @torch.no_grad()
    def predict(self, states):
        # 执行时取标准正态先验的均值 z=0，只需要当前状态。
        style = states.new_zeros((states.size(0), self.style_size))
        return self.decode_actions(states, style)
