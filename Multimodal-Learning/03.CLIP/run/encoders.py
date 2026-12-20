from io import BytesIO
from zipfile import ZipFile

import torch
from PIL import Image
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, ResNet50_Weights, resnet18, resnet50


MINILM = "sentence-transformers/all-MiniLM-L6-v2"
CLIP = "openai/clip-vit-base-patch32"


@torch.no_grad()
def encode_photos(names, archive_path, transform, encoder, device):
    # 按划分文件中的顺序读取照片，保证每行特征都能对上原来的五句描述。
    features = []
    with ZipFile(archive_path) as archive:
        for start in range(0, len(names), 32):
            images = []
            for name in names[start:start + 32]:
                raw = archive.read("Flicker8k_Dataset/" + name)
                with Image.open(BytesIO(raw)) as image:
                    images.append(image.convert("RGB"))
            pixels = transform(images).to(device)
            features.append(encoder(pixels).cpu())
            if (start + 32) % 800 == 0:
                print(f"Encoded {start + 32} / {len(names)} photos")
    return torch.cat(features)


def resnet_features(names, archive_path, network, device):
    if network == "resnet18":
        weights = ResNet18_Weights.IMAGENET1K_V1
        model = resnet18(weights=weights)
    else:
        weights = ResNet50_Weights.IMAGENET1K_V2
        model = resnet50(weights=weights)
    model.fc = torch.nn.Identity()
    model.to(device).eval()
    preprocess = weights.transforms()

    def transform(images):
        return torch.stack([preprocess(image) for image in images])

    return encode_photos(names, archive_path, transform, model, device)


@torch.no_grad()
def minilm_features(sentences, device):
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MINILM)
    model = AutoModel.from_pretrained(MINILM).to(device).eval()
    features = []
    for start in range(0, len(sentences), 128):
        tokens = tokenizer(sentences[start:start + 128], padding=True, truncation=True,
                           max_length=256, return_tensors="pt").to(device)
        # 每个词先结合上下文，再对有效词元求平均，跳过补齐位置。
        states = model(**tokens).last_hidden_state
        mask = tokens.attention_mask.unsqueeze(-1)
        pooled = (states * mask).sum(dim=1) / mask.sum(dim=1)
        features.append(F.normalize(pooled, dim=-1).cpu())
    return torch.cat(features)


@torch.no_grad()
def clip_features(names, sentences, archive_path, device):
    from transformers import AutoTokenizer, CLIPImageProcessor, CLIPModel

    processor = CLIPImageProcessor.from_pretrained(CLIP)
    tokenizer = AutoTokenizer.from_pretrained(CLIP)
    model = CLIPModel.from_pretrained(CLIP).to(device).eval()

    def transform(images):
        return processor(images=images, return_tensors="pt").pixel_values

    def encode_image(pixels):
        visual = model.vision_model(pixel_values=pixels).pooler_output
        return model.visual_projection(visual)

    photos = encode_photos(names, archive_path, transform, encode_image, device)
    text = []
    for start in range(0, len(sentences), 128):
        tokens = tokenizer(sentences[start:start + 128], padding=True, truncation=True,
                           max_length=77, return_tensors="pt").to(device)
        pooled = model.text_model(input_ids=tokens.input_ids,
                                  attention_mask=tokens.attention_mask).pooler_output
        text.append(model.text_projection(pooled).cpu())
    # 预训练 CLIP 的两侧已经在同一空间，归一化后就能算余弦相似度。
    return F.normalize(photos, dim=-1), F.normalize(torch.cat(text), dim=-1)
