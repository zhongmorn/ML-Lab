from torch import nn


class ChartVQA(nn.Module):
    def __init__(self):
        super().__init__()
        # 每个像素都用同一个无偏置映射。黑色背景的特征保持为零。
        self.pixels = nn.Sequential(nn.Conv2d(3, 16, 1, bias=False), nn.ReLU())
        self.words = nn.Embedding(4, 16)

    def forward(self, images, questions, by_height=True):
        # 每个槽按行压成一列，同色柱在每一行只贡献一次。对照组直接统计全部像素。
        if by_height:
            images = images.unflatten(-1, (4, 12)).amax(dim=-1)
        pixels_per_unit = 3 if by_height else 18
        features = self.pixels(images).sum(dim=(2, 3)) / pixels_per_unit

        # 两个颜色词分别给图像特征打分。交换词序，分差恰好变号。
        first, second = self.words(questions).unbind(dim=1)
        return features @ (first - second).T
