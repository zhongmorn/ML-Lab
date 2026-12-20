import torch
from torch import nn

from .data import BOS, EOS, PAD, VOCAB


class Captioner(nn.Module):
    def __init__(self):
        super().__init__()
        # 保留空间顺序，将 32 × 32 的 RGB 图编码为 GRU 初始记忆。
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 12, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(12, 24, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(24 * 8 * 8, 128), nn.Tanh(),
        )
        self.words = nn.Embedding(len(VOCAB), 32, padding_idx=PAD)
        self.gru = nn.GRU(32, 128, batch_first=True)
        self.output = nn.Linear(128, len(VOCAB))

    def forward(self, images, prefix):
        hidden = self.encoder(images).unsqueeze(0)
        states, _ = self.gru(self.words(prefix), hidden)
        return self.output(states)

    @torch.no_grad()
    def generate(self, images):
        # 每张图从 BOS 开始。生成 EOS 后，该句余下的位置只填 PAD。
        hidden = self.encoder(images).unsqueeze(0)
        token = torch.full((len(images), 1), BOS, dtype=torch.long)
        finished = torch.zeros_like(token, dtype=torch.bool)
        predictions = []
        for _ in range(7):
            state, hidden = self.gru(self.words(token), hidden)
            token = self.output(state).argmax(dim=-1)
            token = token.masked_fill(finished, PAD)
            finished |= token == EOS
            predictions.append(token)
        return torch.cat(predictions, dim=1)
