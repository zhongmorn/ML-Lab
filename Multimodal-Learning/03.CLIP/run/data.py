from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from torch.nn import functional as F

from .encoders import clip_features, minilm_features, resnet_features


CACHE = Path.home() / ".cache" / "ml-lab" / "flickr8k"
URL = "https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/"


def download(name):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / name
    if not path.exists():
        print("Downloading", name)
        torch.hub.download_url_to_file(URL + name, str(path))
    return path


def read_captions():
    # 沿用 Flickr8k 的图片划分，同一张照片的五句话始终留在同一组。
    captions = defaultdict(list)
    with ZipFile(download("Flickr8k_text.zip")) as archive:
        for line in archive.read("Flickr8k.token.txt").decode().splitlines():
            key, sentence = line.split("\t", 1)
            captions[key.split("#")[0]].append(sentence)
        splits = [archive.read(f"Flickr_8k.{part}Images.txt").decode().splitlines()
                  for part in ("train", "dev", "test")]
    return splits, captions


# 每组只读取用到的特征。Dropout 对照和原模型共用同一份输入。
PAIRS = {
    "baseline": ("resnet18", "tfidf"),
    "dropout_image": ("resnet18", "tfidf"),
    "dropout_text": ("resnet18", "tfidf"),
    "dropout_both": ("resnet18", "tfidf"),
    "centered": ("resnet18", "tfidf"),
    "resnet50": ("resnet50", "tfidf"),
    "minilm": ("resnet18", "minilm"),
    "resnet50_minilm": ("resnet50", "minilm"),
    "clip_frozen": ("clip_image", "clip_text"),
    "clip_tuned": ("clip_image", "clip_text"),
}


def cached(filename, extract):
    # 固定编码器只跑一次，参数实验复用本地特征。
    path = CACHE / filename
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=True)
    features = extract()
    torch.save(features, path)
    return features


def load_data(experiments, device):
    splits, captions = read_captions()
    sizes = [len(split) for split in splits]
    names = [name for split in splits for name in split]
    sentences = [s for name in names for s in captions[name]]
    needed = {key for group in experiments for key in PAIRS[group]}
    features = {}

    def image_archive():
        return download("Flickr8k_Dataset.zip")

    if "resnet18" in needed:
        features["resnet18"] = cached("resnet18-v1.pt", lambda: resnet_features(
            names, image_archive(), "resnet18", device))
    if "resnet50" in needed:
        features["resnet50"] = cached("resnet50-v2.pt", lambda: resnet_features(
            names, image_archive(), "resnet50", device))
    if "tfidf" in needed:
        # 只用训练集的 30,000 句描述建立词表和逆文档频率。
        vectorizer = TfidfVectorizer(min_df=3, stop_words="english", dtype=np.float32)
        vectorizer.fit(sentences[:5 * sizes[0]])
        features["tfidf"] = torch.from_numpy(vectorizer.transform(sentences).toarray())
    if "minilm" in needed:
        features["minilm"] = cached("minilm-l6-v2.pt", lambda: minilm_features(sentences, device))
    if "clip_image" in needed:
        features["clip_image"], features["clip_text"] = cached(
            "clip-b32.pt", lambda: clip_features(names, sentences, image_archive(), device))
    return features, sizes


def center(features, count):
    # 只从训练样本估计均值，三份数据都减去同一个均值。
    mean = features[:count].mean(dim=0)
    return F.normalize(features - mean, dim=-1)


def prepare(data, group, device):
    features, sizes = data
    image_key, text_key = PAIRS[group]
    images = features[image_key].to(device)
    text = features[text_key].to(device)
    if group in ("centered", "resnet50", "minilm", "resnet50_minilm"):
        images = center(images, sizes[0])
        text = center(text, 5 * sizes[0])
    # 第 i 张图片对应的五句话始终作为一组移动。
    captions = text.view(len(images), 5, -1)
    return list(zip(images.split(sizes), captions.split(sizes)))
