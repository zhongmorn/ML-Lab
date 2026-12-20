import torch
from torch import nn
from torch.nn import functional as F


def encoder():
    # 两次卷积提取局部特征，统一池化后投影到 32 维。
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(), nn.Linear(512, 32),
    )


class DigitMatcher(nn.Module):
    def __init__(self):
        super().__init__()
        # 音频和图像各有一套权重，两张候选图共用图像编码器。
        self.audio_encoder = encoder()
        self.image_encoder = encoder()

    def forward(self, audio, positive, negative):
        sound = F.normalize(self.audio_encoder(audio), dim=1)
        images = torch.cat((positive, negative), dim=0)
        pos, neg = F.normalize(self.image_encoder(images), dim=1).chunk(2)
        d_pos = (sound - pos).norm(dim=1)
        d_neg = (sound - neg).norm(dim=1)
        return d_pos, d_neg


def contrastive_loss(d_pos, d_neg, margin):
    # 同数字尽量接近。不同数字拉开到间隔后，这一项不再产生梯度。
    return 0.5 * (d_pos.square() + F.relu(margin - d_neg).square()).mean()
