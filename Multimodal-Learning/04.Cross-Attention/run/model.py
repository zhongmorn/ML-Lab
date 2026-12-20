import math

import torch
from torch import nn

from .data import QUESTIONS


class GridReader(nn.Module):
    def __init__(self):
        super().__init__()
        # 问题中的行词、列词分别学习。同一行的三个问题共用行词向量。
        self.row_word = nn.Embedding(3, 16)
        self.col_word = nn.Embedding(3, 16)
        self.row_pos = nn.Embedding(3, 16)
        self.col_pos = nn.Embedding(3, 16)
        # 位置向量从零起步，初始时不预先偏向某一行或某一列。
        nn.init.zeros_(self.row_pos.weight)
        nn.init.zeros_(self.col_pos.weight)
        self.visual = nn.Sequential(nn.Flatten(start_dim=2), nn.Linear(64, 96), nn.ReLU())
        self.key = nn.Linear(96, 32)
        self.classifier = nn.Sequential(nn.Linear(96, 64), nn.ReLU(), nn.Linear(64, 10))

    def forward(self, images, words, use_position=True):
        # Q 由两个方向词拼成。K 表示图像及所在行列，V 只含图像信息。
        rows, cols = words.T
        queries = torch.cat((self.row_word(rows), self.col_word(cols)), dim=1)
        values = self.visual(images)
        keys = self.key(values)
        if use_position:
            r, c = QUESTIONS.T
            keys = keys + torch.cat((self.row_pos(r), self.col_pos(c)), dim=1)

        scores = queries @ keys.transpose(1, 2) / math.sqrt(keys.size(-1))
        attention = scores.softmax(dim=-1)
        context = attention @ values
        return self.classifier(context), attention
