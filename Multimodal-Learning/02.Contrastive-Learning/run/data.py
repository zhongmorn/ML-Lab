from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
import wave
from zipfile import ZipFile

import torch
from torch.nn import functional as F
from torchvision.datasets import MNIST


CACHE = Path.home() / ".cache" / "ml-lab"
URL = "https://github.com/Jakobovski/free-spoken-digit-dataset/archive/refs/tags/v1.0.10.zip"


def spectrogram(recording):
    # FSDD 使用 8 kHz 单声道、16 位 PCM。归一化音量后计算短时傅里叶变换。
    with wave.open(BytesIO(recording)) as wav:
        samples = bytearray(wav.readframes(wav.getnframes()))
    signal = torch.frombuffer(samples, dtype=torch.int16).float()
    signal = signal / signal.abs().max().clamp_min(1)
    spectrum = torch.stft(signal, n_fft=256, hop_length=80, window=torch.hann_window(256),
                          return_complex=True)
    # 压缩幅度并把不同长度的录音缩放到同一尺寸。
    energy = spectrum.abs().log1p()
    return F.interpolate(energy[None, None], size=(32, 32), mode="bilinear", align_corners=False)[0]


def load_speech():
    CACHE.mkdir(parents=True, exist_ok=True)
    archive = CACHE / "fsdd-v1.0.10.zip"
    if not archive.exists():
        with urlopen(URL, timeout=60) as response:
            archive.write_bytes(response.read())

    # 按说话人隔离，验证和测试各保留一个训练时未听过的人。
    groups = {"train": [], "val": [], "test": []}
    with ZipFile(archive) as files:
        names = sorted(n for n in files.namelist() if "/recordings/" in n and n.endswith(".wav"))
        for name in names:
            digit, speaker, _ = Path(name).stem.split("_")
            split = {"theo": "val", "yweweler": "test"}.get(speaker, "train")
            groups[split].append((spectrogram(files.read(name)), int(digit)))
    return groups


def load_data():
    speech = load_speech()
    train = MNIST(CACHE, train=True, download=True)
    test = MNIST(CACHE, train=False, download=True)
    datasets = []
    for split, digits, section in (("train", train, slice(5000, None)),
                                   ("val", train, slice(5000)), ("test", test, slice(None))):
        # 手写图按数字分组。标签只用来配对，不进入编码器。
        images = digits.data[section, None].float() / 255
        labels = digits.targets[section]
        pools = [images[labels == d] for d in range(10)]
        audio, spoken = zip(*speech[split])
        datasets.append((torch.stack(audio), torch.tensor(spoken), pools))
    return datasets


def draw_pairs(data, generator):
    # 每段语音配一张同数字图片和一张不同数字图片，负例的数字从其余九个中抽取。
    audio, digits, pools = data
    other = (digits + torch.randint(1, 10, digits.shape, generator=generator)) % 10

    def sample(labels):
        result = torch.empty(len(labels), 1, 28, 28)
        for digit, pool in enumerate(pools):
            ids = torch.where(labels == digit)[0]
            picks = torch.randint(len(pool), (len(ids),), generator=generator)
            result[ids] = pool[picks]
        return result

    return audio, sample(digits), sample(other), other
