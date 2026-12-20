import torch
from torch.nn import functional as F

from .data import QUESTIONS, UNSEEN
from .model import ChartVQA


def percent(correct):
    return 100 * correct.sum().item() / correct.numel()


@torch.no_grad()
def evaluate(model, test, varied):
    model.eval()
    fixed, labels = test
    scores = {}
    for name, images in (("fixed", fixed), ("varied", varied)):
        for method, by_height in (("area", False), ("height", True)):
            logits = model(images, QUESTIONS, by_height)
            correct = (logits > 0) == labels
            scores[name + "_" + method] = {
                "all_pct": percent(correct),
                "seen_pct": percent(correct[:, ~UNSEEN]),
                "unseen_pct": percent(correct[:, UNSEEN]),
            }

    # 取第一道红蓝问题中，两种读图方式预测差异最大的样例。
    question = QUESTIONS[UNSEEN][:1]
    area = model(varied, question, by_height=False).sigmoid().flatten()
    height = model(varied, question).sigmoid().flatten()
    index = int((area - height).abs().argmax())
    example = {"index": index, "truth": bool(labels[index, UNSEEN][0]),
               "area_probability": area[index].item(), "height_probability": height[index].item()}
    return scores, example, (fixed[index], varied[index])


def run_experiment(data, config):
    (images, answers), (val, val_answers), test, varied = data
    words = QUESTIONS[~UNSEEN]
    model = ChartVQA()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    history = []

    for epoch in range(1, config["epochs"] + 1):
        model.train()
        total = 0.0
        for ids in torch.randperm(len(images)).split(config["batch_size"]):
            logits = model(images[ids], words)
            targets = answers[ids][:, ~UNSEEN].float()
            loss = F.binary_cross_entropy_with_logits(logits, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(ids)
        with torch.no_grad():
            model.eval()
            accuracy = percent((model(val, words) > 0) == val_answers[:, ~UNSEEN])
        history.append({"epoch": epoch, "loss": total / len(images), "val_pct": accuracy})
        print(f"Epoch {epoch:2d} | validation {accuracy:.2f}%")

    scores, example, samples = evaluate(model, test, varied)
    print("Test", scores, example)
    return {"config": config, "history": history, "test": scores, "example": example}, samples
