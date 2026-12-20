from math import log
from statistics import mean, stdev

import torch


def recall(hits):
    # 每行代表一次查询，前 k 个候选里至少一个正确就算命中。
    return {f"R@{k}": 100 * hits[:, :k].any(dim=1).sum().item() / len(hits)
            for k in (1, 5, 10)}


def evaluate(scores):
    # 行对应照片，列对应描述。相同分数按原编号排序。
    ids = torch.arange(len(scores), device=scores.device)
    text_order = scores.argsort(dim=1, descending=True, stable=True)
    image_order = scores.T.argsort(dim=1, descending=True, stable=True)
    text_hits = text_order[:, :10] // 5 == ids[:, None]
    image_hits = image_order[:, :10] == ids.repeat_interleave(5)[:, None]
    return {"image_to_text": recall(text_hits), "text_to_image": recall(image_hits)}


def mean_r5(metrics):
    return (metrics["image_to_text"]["R@5"] + metrics["text_to_image"]["R@5"]) / 2


def example(scores):
    # 用测试集第一张照片和第一句话说明两个方向的正确结果各排第几。
    row = scores[0].argsort(descending=True, stable=True)
    col = scores[:, 0].argsort(descending=True, stable=True)
    return {"text_ids": row[:5].tolist(), "image_ids": col[:5].tolist(),
            "text_rank": int(torch.where(row < 5)[0][0]) + 1,
            "image_rank": int(torch.where(col == 0)[0][0]) + 1}


def similarity(images, captions):
    return images @ captions.flatten(0, 1).T


def popularity(candidates, reference, temperature):
    # 对很多训练查询都给高分的候选，区分度可能较低。只用训练集作为参照。
    scores = candidates @ reference.T
    return temperature * (torch.logsumexp(scores / temperature, dim=1) - log(len(reference)))


def penalties(train, query, temperature):
    train_images, train_text = train
    images, text = query
    image_bias = popularity(images, train_text.flatten(0, 1), temperature)
    text_bias = popularity(text.flatten(0, 1), train_images, temperature)
    return image_bias[:, None] + text_bias[None, :]


def select_correction(features, config):
    # 相同的校正强度用于全部种子，按平均验证分选择。
    scores = [similarity(*val) for _, val, _ in features]
    trials = []
    for temp in config["correction_temperatures"]:
        bias = [penalties(train, val, temp) for train, val, _ in features]
        for weight in config["correction_weights"]:
            values = [mean_r5(evaluate(s - weight * b)) for s, b in zip(scores, bias)]
            trials.append({"temperature": temp, "weight": weight, "val_r5": mean(values)})
    return max(trials, key=lambda item: item["val_r5"]), trials


def measure(features, records, correction=None):
    runs = []
    for (train, val, test), record in zip(features, records):
        val_scores = similarity(*val)
        test_scores = similarity(*test)
        if correction is not None:
            temp, weight = correction["temperature"], correction["weight"]
            val_scores -= weight * penalties(train, val, temp)
            test_scores -= weight * penalties(train, test, temp)
        runs.append({**record, "validation_r5": mean_r5(evaluate(val_scores)),
                     "test": evaluate(test_scores), "example": example(test_scores)})
    return {"summary": summarize(runs), "runs": runs}


def summarize(runs):
    # 测试结果逐次统计，再算均值和样本标准差。预训练直测只有一次结果。
    summary = {}
    for direction in ("image_to_text", "text_to_image"):
        result = {}
        for key in ("R@1", "R@5", "R@10"):
            values = [run["test"][direction][key] for run in runs]
            result[key] = mean(values)
            if key == "R@5" and len(values) > 1:
                result["R@5_std"] = stdev(values)
        summary[direction] = result
    summary["validation_r5"] = mean(run["validation_r5"] for run in runs)
    return summary
