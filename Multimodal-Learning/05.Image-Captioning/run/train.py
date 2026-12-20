import torch
from torch.nn import functional as F

from .data import PAD, make_scenes, decode
from .model import Captioner


@torch.no_grad()
def evaluate(model, data):
    model.eval()
    images, captions = data
    predicted = torch.cat([model.generate(batch) for batch in images.split(256)])
    correct = predicted == captions[:, 1:]
    # 关系词始终在第三个预测位置。整句要连结束位置也预测正确。
    metrics = {
        "relation_pct": 100 * correct[:, 2].sum().item() / len(images),
        "exact_pct": 100 * correct.all(dim=1).sum().item() / len(images),
    }
    return metrics, predicted


def train_model(config, offsets, validation):
    # 两组模型共享初始权重和场景生成种子，只改变第二个物体可选的颜色。
    torch.manual_seed(config["seed"])
    generator = torch.Generator().manual_seed(config["seed"])
    model = Captioner()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    history = []
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        total = 0.0
        for start in range(0, config["train_scenes"], config["batch_size"]):
            n = min(config["batch_size"], config["train_scenes"] - start)
            images, captions = make_scenes(n, offsets, generator)
            logits = model(images, captions[:, :-1])
            targets = captions[:, 1:]
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=PAD)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * n
        metrics, _ = evaluate(model, validation)
        history.append({"epoch": epoch, "loss": total / config["train_scenes"], **metrics})
        print(f"Offsets {offsets} | epoch {epoch:2d} | validation {metrics['exact_pct']:.2f}%")
    return model, history


def run_experiment(config):
    generator = torch.Generator().manual_seed(config["seed"] + 1)
    validation = make_scenes(config["validation_scenes"], (1, 4), generator)
    different = make_scenes(config["test_scenes_per_group"], (1, 4), generator)
    same = make_scenes(config["test_scenes_per_group"], (0, 1), generator)

    # 先只见异色物体，再用包含同色物体的独立训练作对照。
    report = {"config": config}
    targets = same[1][:, 1:]
    predictions = []
    for name, offsets in (("different_only", (1, 4)), ("all_colors", (0, 4))):
        model, history = train_model(config, offsets, validation)
        seen, _ = evaluate(model, different)
        matched, predicted = evaluate(model, same)
        predictions.append(predicted)
        report[name] = {"history": history, "different": seen, "same": matched}
        print(name, "different", seen, "same", matched)
    # 每种颜色取一张，优先展示第一组出错的样例。完整准确率仍按所有图片计算。
    errors = (predictions[0] != targets).any(dim=1)
    ids = []
    for color in targets[:, 0].unique():
        rows = torch.where(targets[:, 0] == color)[0]
        ids.append(int(rows[errors[rows].int().argmax()]))
    report["example_ids"] = ids
    report["targets"] = [decode(row) for row in targets[ids]]
    for key, predicted in zip(("different_only", "all_colors"), predictions):
        report[key]["predictions"] = [decode(row) for row in predicted[ids]]
    return report, same[0][ids]
