"""固定数据和训练步数，一次只改层数、宽度、头数中的一项。"""
import json
import sys
from pathlib import Path
from statistics import median

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from bench import measure, setup, write_results
from training import CONFIG, build_model, prepare_data
from plot import plot_scaling


def architectures(sweep):
    # 结构使用独立字典，不改动其他实验的公共配置。
    base = {key: CONFIG[key] for key in ("layers", "width", "num_heads")}
    variants = {"Base": base}
    for key, prefix in [("layers", "L"), ("width", "D"), ("num_heads", "H")]:
        for value in sweep[key]:
            variants[f"{prefix}{value}"] = {**base, key: value}
    return variants


def train_one(config, data, checkpoints, show_example=False):
    vocab_size, batches, validation = data
    model = build_model(vocab_size, config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    losses, example = [], []
    seconds, peak_mib = 0.0, 0.0

    @torch.no_grad()
    def evaluate():
        x, y = validation
        logits = model(x)
        losses.append(F.cross_entropy(logits.flatten(0, 1), y.flatten()).item())
        if show_example:
            # 第一条验证文本从 <BOS> 算起，位置 2 和 11 分别预测“什”和“草”。
            positions = [2, 11]
            targets = y[0, positions]
            probabilities = logits[0, positions].softmax(dim=-1)
            correct = probabilities.gather(1, targets[:, None])
            example.append(correct.flatten().tolist())

    # 每段只计训练时间。第 0 步和每段结束时都在同一份验证集上测量。
    def update(group):
        for x, y in group:
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
            loss.backward()
            optimizer.step()
            del logits, loss

    evaluate()
    for start, stop in zip(checkpoints, checkpoints[1:]):
        elapsed, peak = measure(lambda: update(batches[start:stop]))
        if start >= config["warmup_steps"]:
            seconds += elapsed
            peak_mib = max(peak_mib, peak)
        evaluate()

    row = {
        "seed": config["seed"],
        "parameters": sum(p.numel() for p in model.parameters()),
        "seconds": seconds, "peak_mib": peak_mib, "validation": losses,
    }
    if show_example:
        row["example_probabilities"] = example
    return row


def main():
    setup()
    sweep = json.loads((ROOT / "configs.json").read_text(encoding="utf-8"))
    warmup = CONFIG["warmup_steps"]
    steps = [0, warmup, *sweep["eval_steps"]]
    if any(stop <= start for start, stop in zip(steps, steps[1:])):
        raise ValueError("验证步数必须递增，并且在预热结束之后。")

    # 所有结构与初始化都复用同一份抽样表，初始化种子不参与数据划分。
    common = {**CONFIG, "timed_steps": steps[-1] - warmup}
    data = prepare_data(common)
    tokens = sum((y != -100).sum().item() for _, y in data[1][warmup:])
    variants = architectures(sweep)
    trials = {name: [] for name in variants}
    names = list(variants)
    for repeat, seed in enumerate(sweep["init_seeds"]):
        first = (repeat * 3) % len(names)
        for name in names[first:] + names[:first]:
            config = {**common, **variants[name], "seed": seed}
            row = train_one(config, data, steps, show_example=(repeat == 0 and name == "Base"))
            trials[name].append(row)
            print(f"Seed {seed} | {name:4} | {tokens/row['seconds']:,.0f} tokens/s | "
                  f"{row['peak_mib']:.1f} MiB | loss {row['validation'][-1]:.4f}", flush=True)

    # 速度和每个验证点取中位数，显存取所有试验的最大峰值。
    results = {}
    for name, rows in trials.items():
        duration = median(r["seconds"] for r in rows)
        results[name] = {
            **variants[name], "parameters": rows[0]["parameters"],
            "tokens_per_s": tokens / duration, "ms_per_step": duration * 1000 / common["timed_steps"],
            "peak_mib": max(r["peak_mib"] for r in rows),
            "validation": [median(values) for values in zip(*(r["validation"] for r in rows))],
            "trials": rows,
        }
    report = {"data_seed": common["seed"], "batch_size": common["batch_size"],
              "vocab_size": data[0], "length": data[1][0][0].shape[1],
              "learning_rate": common["learning_rate"], "timed_tokens": tokens,
              "eval_steps": steps, "results": results}
    output = write_results(ROOT, report)
    plot_scaling(report, output / "comparison.png")


if __name__ == "__main__":
    main()
