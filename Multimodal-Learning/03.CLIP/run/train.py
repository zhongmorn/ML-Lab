from copy import deepcopy
from itertools import product
from statistics import mean

import torch

from .data import prepare
from .model import MiniCLIP, contrastive_loss
from .retrieval import evaluate, mean_r5, measure, select_correction


def train_one(train, val, config, seed, lr, temperature, group):
    photos, captions = train
    # 固定相同的抽样顺序，避免投影层大小影响每轮的照片分组。
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = MiniCLIP(photos.size(-1), captions.size(-1), group, config["dropout"]).to(photos.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    best_score = -1

    for epoch in range(1, config["epochs"] + 1):
        model.train()
        total = torch.zeros((), device=photos.device)
        order = torch.randperm(len(photos), generator=generator).to(photos.device)
        for ids in order.split(config["batch_size"]):
            scores = model(photos[ids], captions[ids])
            loss = contrastive_loss(scores, temperature)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(ids)

        # 只用验证集的双向平均 R@5 选轮次，测试集不参与选轮。
        model.eval()
        with torch.no_grad():
            metrics = evaluate(model(*val))
        score = mean_r5(metrics)
        history.append({"epoch": epoch, "loss": total.item() / len(photos), "val_r5": score})
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_weights = deepcopy(model.state_dict())

    model.load_state_dict(best_weights)
    return model, {"seed": seed, "best_epoch": best_epoch, "history": history, "best_r5": best_score}


def select_models(train, val, config, group):
    # 普通投影使用统一参数。预训练 CLIP 只微调新加的两个矩阵，比较更小的学习率。
    settings = [(config["learning_rate"], config["temperature"])]
    if group == "clip_tuned":
        settings = product(config["clip_learning_rates"], config["clip_temperatures"])

    trials = []
    best = -1
    for lr, temperature in settings:
        fitted = [train_one(train, val, config, seed, lr, temperature, group)
                  for seed in config["seeds"]]
        score = mean(info["best_r5"] for model, info in fitted)
        trial = {"learning_rate": lr, "temperature": temperature, "val_r5": score}
        trials.append(trial)
        print(f"  lr {lr} | temperature {temperature} | mean validation R@5 {score:.2f}%")
        if score > best:
            best = score
            selected = fitted
            params = trial
    return selected, params, trials


def run_experiment(data, config, device):
    results = {}
    for group in config["experiments"]:
        print("Running", group)
        splits = prepare(data, group, device)
        if group == "clip_frozen":
            # 只做推理。没有随机训练，直接测一次。
            features, records = [splits], [{}]
            results[group] = measure(features, records)
        else:
            fitted, params, trials = select_models(splits[0], splits[1], config, group)
            with torch.no_grad():
                features = [[model.project(*split) for split in splits] for model, info in fitted]
            records = [info for model, info in fitted]
            results[group] = measure(features, records)
            results[group].update({"parameters": params, "trials": trials})

        if group in ("clip_frozen", "clip_tuned"):
            # 保持编码器和投影不变，单独检查调整候选分数能带来多少变化。
            correction, trials = select_correction(features, config)
            corrected = measure(features, [{"seed": r.get("seed")} for r in records], correction)
            corrected.update({"parameters": correction, "trials": trials})
            results[group + "_corrected"] = corrected
            print(f"  Corrected validation R@5 {correction['val_r5']:.2f}%")

    selected = max(results, key=lambda key: results[key]["summary"]["validation_r5"])
    print("Selected by validation R@5", selected)
    return {"config": config, "device": str(device), "selected": selected, "experiments": results}
