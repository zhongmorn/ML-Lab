import torch
from torch import nn
from torch.nn import functional as F


class MiniCLIP(nn.Module):
    def __init__(self, image_dim, text_dim, group, dropout):
        super().__init__()
        if group == "clip_tuned":
            # 从恒等变换开始，保留预训练模型已经学好的对齐关系。
            self.image = nn.Linear(image_dim, image_dim, bias=False)
            self.text = nn.Linear(text_dim, text_dim, bias=False)
            nn.init.eye_(self.image.weight)
            nn.init.eye_(self.text.weight)
        else:
            self.image = nn.Linear(image_dim, 128)
            self.text = nn.Linear(text_dim, 128)

        # 在投影前随机遮住一部分输入特征。验证和测试时 model.eval() 会关闭 Dropout。
        if group in ("dropout_image", "dropout_both"):
            self.image = nn.Sequential(nn.Dropout(dropout), self.image)
        if group in ("dropout_text", "dropout_both"):
            self.text = nn.Sequential(nn.Dropout(dropout), self.text)

    def project(self, photos, captions):
        visual = F.normalize(self.image(photos), dim=-1)
        text = F.normalize(self.text(captions), dim=-1)
        return visual, text

    def forward(self, photos, captions):
        visual, text = self.project(photos, captions)
        return visual @ text.flatten(0, 1).T


def contrastive_loss(scores, temperature):
    # 同一照片的五条描述都是正例，反向查询时每句只有一张对应照片。
    batch = len(scores)
    logits = scores / temperature
    owners = torch.arange(batch, device=scores.device).repeat_interleave(5)
    targets = F.one_hot(owners, batch).T.float() / 5
    image_loss = F.cross_entropy(logits, targets)
    text_loss = F.cross_entropy(logits.T, owners)
    return (image_loss + text_loss) / 2
