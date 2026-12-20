import torch
from torch.nn import functional as F

from .data import QUESTIONS, make_grids
from .model import GridReader


def percent(mask):
    return 100 * mask.sum().item() / mask.numel()


@torch.no_grad()
def evaluate(model, data):
    model.eval()
    images, labels = data
    logits, attention = model(images, QUESTIONS)
    correct = logits.argmax(dim=-1) == labels
    # 去掉位置向量，或只错移方向词，答案保持不变。
    no_position, _ = model(images, QUESTIONS, use_position=False)
    shifted, _ = model(images, QUESTIONS.roll(1, dims=0))
    return {
        "seen_pct": percent(correct[:, :-1]), "bottom_right_pct": percent(correct[:, -1]),
        "all_pct": percent(correct),
        "location_pct": percent(attention.argmax(dim=-1) == torch.arange(9)),
        "no_position_pct": percent(no_position.argmax(dim=-1) == labels),
        "shifted_pct": percent(shifted.argmax(dim=-1) == labels),
        "first_grid": {"truth": labels[0].tolist(), "prediction": logits[0].argmax(-1).tolist(),
                       "bottom_right_weights": attention[0, -1].tolist()},
    }


def run_experiment(data, config):
    train, val, test = data
    generator = torch.Generator().manual_seed(config["seed"])
    validation = make_grids(val, config["validation_grids"], generator)
    testing = make_grids(test, config["test_grids"], generator)
    model = GridReader()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    history = []
    # 训练和验证只问前八个位置，右下角的图片仍在九宫格中。
    words = QUESTIONS[:-1]
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        images, labels = make_grids(train, config["train_grids"], generator)
        total = 0.0
        for ids in torch.arange(len(images)).split(config["batch_size"]):
            logits, _ = model(images[ids], words)
            targets = labels[ids, :-1]
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(ids)
        with torch.no_grad():
            model.eval()
            logits, _ = model(validation[0], words)
            accuracy = percent(logits.argmax(-1) == validation[1][:, :-1])
        history.append({"epoch": epoch, "loss": total / len(images), "val_pct": accuracy})
        print(f"Epoch {epoch:2d} | validation {accuracy:.2f}%")

    metrics = evaluate(model, testing)
    print("Test", metrics)
    return {"config": config, "history": history, "test": metrics}, testing[0][0]
