from pathlib import Path

import torch
from torchvision.datasets import FashionMNIST


# 与图像分类实验共用缓存。缺少数据时由 torchvision 下载。
DATA_ROOT = Path(__file__).resolve().parents[3] / "Deep-Learning" / "03.Classification" / "data"
CLASSES = ("T-shirt", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot")
LEVELS = ("off", "low", "medium", "high")


def lower_coverage(images, threshold):
    # 只取下半图，分别计算整体、中间四列、底部七行的前景比例。
    lower = (images[:, 14:] >= threshold).float()
    overall = lower.mean(dim=(1, 2))
    center = lower[:, :, 12:16].mean(dim=(1, 2))
    bottom = lower[:, 7:].mean(dim=(1, 2))
    return torch.stack((overall, center, bottom), dim=1)


def encode(images, labels, threshold):
    # 低、中、高分别用 1、2、3 表示，0 专门表示不提供属性。
    images = images.float() / 255
    ratios = lower_coverage(images, threshold)
    attributes = 1 + (ratios >= 1 / 3).long() + (ratios >= 2 / 3).long()
    return images, attributes, labels


def load_data(config):
    training = FashionMNIST(DATA_ROOT, train=True, download=True)
    testing = FashionMNIST(DATA_ROOT, train=False, download=True)

    # 沿用 03.Classification 的分层划分，每类留出 10% 作验证集。
    generator = torch.Generator().manual_seed(config["split_seed"])
    train, val = [], []
    for label in range(10):
        indices = torch.where(training.targets == label)[0]
        shuffled = indices[torch.randperm(len(indices), generator=generator)]
        count = len(indices) // 10
        val.append(shuffled[:count])
        train.append(shuffled[count:])

    threshold = config["pixel_threshold"]
    train_ids, val_ids = torch.cat(train), torch.cat(val)
    return (
        encode(training.data[train_ids], training.targets[train_ids], threshold),
        encode(training.data[val_ids], training.targets[val_ids], threshold),
        encode(testing.data, testing.targets, threshold),
    )


def select_inputs(data, mode):
    # 四组共用同一网络。屏蔽的输入恒为零，完整图只用于参照。
    images, attributes, labels = data
    if mode == "full":
        return images, torch.zeros_like(attributes), labels
    if mode == "attributes":
        return torch.zeros_like(images), attributes, labels
    upper = images.clone()
    upper[:, 14:] = 0
    if mode == "image":
        attributes = torch.zeros_like(attributes)
    return upper, attributes, labels
