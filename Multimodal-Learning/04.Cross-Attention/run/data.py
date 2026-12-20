import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


# 按从上到下、从左到右的顺序列出九个问题。最后一个问题只用于测试。
ROWS = ("top", "middle", "bottom")
COLS = ("left", "center", "right")
QUESTIONS = torch.cartesian_prod(torch.arange(3), torch.arange(3))


def load_data(seed):
    # 先按原图分层切分，再分别组九宫格，避免同一笔迹跨集合出现。
    digits = load_digits()
    ids = list(range(len(digits.target)))
    train, test = train_test_split(ids, test_size=360, stratify=digits.target, random_state=seed)
    train, val = train_test_split(train, test_size=180, stratify=digits.target[train], random_state=seed)
    images = torch.tensor(digits.images, dtype=torch.float32) / 16
    groups = []
    for split in (train, val, test):
        groups.append([images[split][digits.target[split] == d] for d in range(10)])
    return groups


def make_grids(pools, count, generator):
    # 九格独立抽取，允许数字重复，不能用排除法猜出某一格。
    labels = torch.randint(10, (count, 9), generator=generator)
    images = torch.empty(count, 9, 8, 8)
    for digit, pool in enumerate(pools):
        mask = labels == digit
        picks = torch.randint(len(pool), (int(mask.sum()),), generator=generator)
        images[mask] = pool[picks]
    return images, labels
