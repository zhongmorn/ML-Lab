from itertools import combinations, permutations

import torch


COLORS = ("red", "green", "blue", "yellow")
RGB = torch.tensor([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [1., 1., 0.]])
# 问题的两个词按顺序代表“哪种颜色的柱子比哪种颜色的柱子高”。
QUESTIONS = torch.tensor(list(permutations(range(4), 2)))
# 红蓝两个方向只在测试中提问。
UNSEEN = (QUESTIONS == COLORS.index("red")).any(dim=1) & (QUESTIONS == COLORS.index("blue")).any(dim=1)


def render(heights, order, widths):
    # 每个槽宽 12 像素，柱高每单位占 3 行。颜色位置打乱，答案不依赖左右顺序。
    y = torch.arange(30).view(1, 1, 30, 1)
    x = torch.arange(12).view(1, 1, 1, 12)
    levels = heights.gather(1, order)
    active = (y >= 30 - 3 * levels[:, :, None, None]) & ((x - 5.5).abs() < widths[:, :, None, None] / 2)
    rgb = active[:, :, None] * RGB[order][:, :, :, None, None]
    return rgb.permute(0, 2, 3, 1, 4).reshape(-1, 3, 30, 48)


def load_data(seed):
    # 从 1 到 9 选四种不同高度。先按无序高度组合划分，再遍历 24 种颜色分配。
    rng = torch.Generator().manual_seed(seed)
    sets = torch.tensor(list(combinations(range(1, 10), 4)))
    sets = sets[torch.randperm(len(sets), generator=rng)]
    assignments = torch.tensor(list(permutations(range(4))))

    def make_group(subset):
        heights = subset[:, assignments].reshape(-1, 4)
        order = torch.rand(len(heights), 4, generator=rng).argsort(dim=1)
        left, right = QUESTIONS.T
        answers = heights[:, left] > heights[:, right]
        fixed = render(heights, order, torch.full_like(order, 6))
        return (fixed, answers), heights, order

    # 对同一批测试图只改变柱宽，保留高度、颜色和顺序。
    train, _, _ = make_group(sets[:90])
    val, _, _ = make_group(sets[90:106])
    test, heights, order = make_group(sets[106:])
    widths = 2 * torch.randint(1, 6, order.shape, generator=rng)
    varied = render(heights, order, widths)
    return train, val, test, varied
