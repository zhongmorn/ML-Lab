from statistics import mean, pstdev

import torch
from torch.nn import functional as F

from .data import CLASSES, LEVELS, lower_coverage, select_inputs
from .model import FeatureFusion


MODES = ("image", "attributes", "fusion", "full")


def accuracy(logits, labels):
    correct = (logits.argmax(dim=1) == labels).sum().item()
    return 100 * correct / len(labels)


def train(train_data, val_data, config, seed):
    # 每个对照组用相同的初始参数和每轮抽样顺序。
    torch.manual_seed(seed)
    model = FeatureFusion()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    images, attributes, labels = train_data
    val_images, val_attrs, val_labels = val_data
    history = []

    for epoch in range(1, config["epochs"] + 1):
        model.train()
        total_loss = 0.0
        order = torch.randperm(len(labels))
        for batch in order.split(config["batch_size"]):
            # 两条分支共同预测类别，交叉熵沿拼接点传回各自的参数。
            logits = model(images[batch], attributes[batch])
            loss = F.cross_entropy(logits, labels[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)

        # 每轮只看验证集，测试集留到训练结束。
        model.eval()
        with torch.no_grad():
            val_logits = model(val_images, val_attrs)
        history.append({
            "epoch": epoch,
            "train_loss": total_loss / len(labels),
            "val_accuracy_pct": accuracy(val_logits, val_labels),
        })
    return model, history


@torch.no_grad()
def test(model, data):
    images, attributes, labels = data
    logits = model(images, attributes)
    return accuracy(logits, labels), logits.softmax(dim=1)


def compare_predictions(test_data, predictions, threshold):
    # 统计融合后改对和改错的数量，并各取测试集中首次出现的样本。
    images, attributes, labels = test_data
    image_ok = predictions["image"].argmax(dim=1) == labels
    fusion_ok = predictions["fusion"].argmax(dim=1) == labels
    cases = {
        "corrected": ~image_ok & fusion_ok,
        "regressed": image_ok & ~fusion_ok,
        "both_correct": image_ok & fusion_ok,
        "both_wrong": ~image_ok & ~fusion_ok,
    }
    counts = {name: mask.sum().item() for name, mask in cases.items()}
    examples = []
    ratios = lower_coverage(images, threshold)
    for name, mask in cases.items():
        if not counts[name]:
            continue
        i = torch.where(mask)[0][0].item()
        examples.append({
            "case": name, "index": i, "label": CLASSES[labels[i]],
            "coverage": ratios[i].tolist(),
            "attributes": [LEVELS[j] for j in attributes[i]],
            "predictions": {mode: CLASSES[probs[i].argmax()] for mode, probs in predictions.items()},
            "fusion_probabilities": predictions["fusion"][i].tolist(),
        })
    return counts, examples


def run_experiment(datasets, config):
    train_data, val_data, test_data = datasets
    # 固定同一个置换，将每张图的三个属性一起重排，保留原属性分布。
    generator = torch.Generator().manual_seed(config["split_seed"])
    permutation = torch.randperm(len(test_data[2]), generator=generator)
    runs = []
    for seed in config["seeds"]:
        results, predictions = {}, {}
        for mode in MODES:
            train_inputs = select_inputs(train_data, mode)
            val_inputs = select_inputs(val_data, mode)
            model, history = train(train_inputs, val_inputs, config, seed)
            inputs = select_inputs(test_data, mode)
            score, predictions[mode] = test(model, inputs)
            results[mode] = {"history": history, "test_accuracy_pct": score}
            print(f"Seed {seed} | {mode:10s} | val {history[-1]['val_accuracy_pct']:.2f}% "
                  f"| test {score:.2f}%", flush=True)

            # 使用同一个融合模型，推理时只打乱属性，不再训练。
            if mode == "fusion":
                images, attributes, labels = inputs
                shuffled, _ = test(model, (images, attributes[permutation], labels))
                results["shuffled"] = {"test_accuracy_pct": shuffled}
                print(f"Seed {seed} | shuffled   | test {shuffled:.2f}%", flush=True)
                if seed == config["seeds"][0]:
                    embedding = model.embedding.weight.detach().tolist()

        counts, examples = compare_predictions(test_data, predictions, config["pixel_threshold"])
        runs.append({"seed": seed, "models": results, "paired_counts": counts})
        if seed == config["seeds"][0]:
            first_examples = examples

    # 不同种子共用一份数据划分，汇总各组测试准确率。
    summary = {}
    for mode in (*MODES, "shuffled"):
        scores = [run["models"][mode]["test_accuracy_pct"] for run in runs]
        summary[mode] = {"mean_pct": mean(scores), "std_pct": pstdev(scores)}
    return {
        "config": config, "sizes": [len(data[2]) for data in datasets],
        "classes": CLASSES, "summary": summary, "runs": runs,
        "example_seed": config["seeds"][0], "embedding": embedding, "examples": first_examples,
    }
