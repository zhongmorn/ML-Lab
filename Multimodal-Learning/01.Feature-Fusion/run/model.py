import torch
from torch import nn


class FeatureFusion(nn.Module):
    def __init__(self):
        super().__init__()
        # 图像编码为 64 维。三个属性共用一张表，每个编号查出 4 个数。
        self.image_encoder = nn.Sequential(nn.Flatten(), nn.Linear(784, 64), nn.ReLU())
        self.embedding = nn.Embedding(4, 4, padding_idx=0)

        # 先融合两路特征，再由同一个分类器给出 10 个类别的分数。
        self.classifier = nn.Sequential(
            nn.Linear(64 + 3 * 4, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, images, attributes):
        image_features = self.image_encoder(images)
        attr_features = self.embedding(attributes).flatten(1)
        features = torch.cat((image_features, attr_features), dim=1)
        return self.classifier(features)
