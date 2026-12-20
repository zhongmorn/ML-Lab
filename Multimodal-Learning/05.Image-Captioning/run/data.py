import torch


COLORS = ("red", "green", "blue", "yellow")
SHAPES = ("circle", "square", "triangle")
VOCAB = ("<pad>", "<bos>", "<eos>", *COLORS, *SHAPES, "left", "of", "above")
PAD, BOS, EOS = 0, 1, 2
RED, CIRCLE, LEFT, OF, ABOVE = [VOCAB.index(w) for w in ("red", "circle", "left", "of", "above")]
RGB = torch.tensor([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [1., 1., 0.]])


def render(colors, shapes, vertical, generator):
    # 横排时先描述左边，竖排时先描述上面。每个中心最多移动一个像素。
    offsets = torch.tensor([-8, 8])
    jitter = torch.randint(-1, 2, (len(colors), 2, 2), generator=generator)
    cx = 16 + (~vertical[:, None]) * offsets + jitter[:, :, 0]
    cy = 16 + vertical[:, None] * offsets + jitter[:, :, 1]
    size = torch.randint(4, 7, colors.shape, generator=generator)[:, :, None, None]
    y, x = torch.meshgrid(torch.arange(32), torch.arange(32), indexing="ij")
    dx = x - cx[:, :, None, None]
    dy = y - cy[:, :, None, None]

    # 三种形状都只由像素坐标决定，两块图形互不重叠。
    circle = dx.square() + dy.square() <= size.square()
    square = (dx.abs() <= size) & (dy.abs() <= size)
    triangle = (dy.abs() <= size) & (2 * dx.abs() <= dy + size)
    kinds = shapes[:, :, None, None]
    mask = torch.where(kinds == 0, circle, torch.where(kinds == 1, square, triangle))
    brightness = 0.7 + 0.3 * torch.rand(*colors.shape, 1, generator=generator)
    paint = RGB[colors] * brightness
    return (paint[:, :, :, None, None] * mask[:, :, None]).sum(dim=1)


def make_scenes(count, offsets, generator):
    # 偏移 0 表示同色，1 到 3 表示异色。两个形状分别抽取。
    first = torch.randint(4, (count,), generator=generator)
    shift = torch.randint(*offsets, (count,), generator=generator)
    colors = torch.stack((first, (first + shift) % 4), dim=1)
    shapes = torch.randint(3, (count, 2), generator=generator)
    vertical = torch.randint(2, (count,), generator=generator).bool()
    images = render(colors, shapes, vertical, generator)

    # 两种句式长度不同。短句的结束标记后补一个 PAD。
    a, b = (colors + RED).T
    x, y = (shapes + CIRCLE).T
    def word(index):
        return torch.full_like(a, index)

    across = torch.stack((word(BOS), a, x, word(LEFT), word(OF), b, y, word(EOS)), dim=1)
    down = torch.stack((word(BOS), a, x, word(ABOVE), b, y, word(EOS), word(PAD)), dim=1)
    captions = torch.where(vertical[:, None], down, across)
    return images, captions


def decode(tokens):
    words = []
    for index in tokens.tolist():
        if index == EOS:
            break
        words.append(VOCAB[index])
    return " ".join(words)
