"""对照实验共用 Transformer、数据和计时方式，每个 main.py 定义一次参数更新。"""
import json

import torch
from torch import nn
from torch.nn import functional as F

from bench import ROOT, measure, save, setup, summarize
from run.model import TransformerBlock, TransformerLM
from run.train import build_vocab, load_training_texts
from tools.batch import language_model_rows


CONFIG = json.loads((ROOT / "configs.json").read_text(encoding="utf-8"))


def prepare_data(config=CONFIG):
    # 固定抽取 128 条留作验证，其余语料用于建词表和训练。
    rng = torch.Generator().manual_seed(config["seed"])
    texts = load_training_texts()
    order = torch.randperm(len(texts), generator=rng)
    train = [texts[i] for i in order[128:]]
    val = [texts[i] for i in order[:128]]
    vocab = build_vocab(train)
    x, y = language_model_rows(train, vocab, 64)
    validation = tuple(t.cuda() for t in language_model_rows(val, vocab, 64))

    # 同一张抽样表供全部配置复用。数据传输和读取文件不计时。
    steps = config["warmup_steps"] + config["timed_steps"]
    rows = torch.randint(len(x), (steps, config["batch_size"]), generator=rng)
    batches = list(zip(x[rows].cuda().unbind(), y[rows].cuda().unbind()))
    return len(vocab), batches, validation


def build_model(vocab_size, config=CONFIG):
    # 复用 04.Transformer 的结构，堆叠独立的计算块，放大显存差异。
    torch.manual_seed(config["seed"])
    width, heads = config["width"], config["num_heads"]
    model = TransformerLM(vocab_size, width, heads, max_length=64)
    extra = [TransformerBlock(width, heads) for _ in range(config["layers"] - 1)]
    model.block = nn.Sequential(model.block, *extra)
    return model.cuda()


@torch.no_grad()
def validation_loss(model, validation):
    # 各组在同一批留出文本上以 FP32 计算每个有效词元的交叉熵。
    x, y = validation
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()


def trial(vocab_size, batches, validation, make_step, option, check, config):
    model = build_model(vocab_size, config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    step = make_step(model, optimizer, option)
    split = config["warmup_steps"]

    # 第一次重复时保存首步梯度，在计时外检查算法是否改变了更新方向。
    info = {}
    if check:
        info["parameters"] = sum(p.numel() for p in model.parameters())
        info["initial_loss"] = validation_loss(model, validation)
    for i, (x, y) in enumerate(batches[:split]):
        step(x, y)
        if check and i == 0:
            info["gradient"] = torch.cat([p.grad.flatten() for p in model.parameters()]).cpu()

    def timed_steps():
        for x, y in batches[split:]:
            step(x, y)

    timing = measure(timed_steps)
    completed = optimizer.state[next(model.parameters())]["step"].item()
    if completed != len(batches):
        raise RuntimeError("优化器跳过了更新，不能直接比较吞吐量。")
    if check:
        info["final_loss"] = validation_loss(model, validation)
    return timing, info


def compare(folder, title, options, make_step, config=CONFIG):
    setup()
    vocab_size, batches, validation = prepare_data(config)
    timed = batches[config["warmup_steps"]:]
    tokens = sum((y != -100).sum().item() for _, y in timed)
    trials = {name: [] for name in options}
    results = {}

    # 每轮轮换起跑顺序，减少其他程序负载、显卡升温带来的顺序影响。
    names = list(options)
    for repeat in range(config["repeats"]):
        first = repeat % len(names)
        for name in names[first:] + names[:first]:
            timing, info = trial(vocab_size, batches, validation, make_step, options[name], repeat == 0, config)
            trials[name].append(timing)
            if repeat == 0:
                gradient = info.pop("gradient")
                if name == names[0]:
                    baseline = gradient
                info["max_grad_error"] = (gradient - baseline).abs().max().item()
                results[name] = info
            print(f"Run {repeat + 1} | {name:12} | {tokens/timing[0]:,.0f} tokens/s | "
                  f"{timing[1]:.1f} MiB", flush=True)

    for name, result in results.items():
        result.update(summarize(trials[name]))
        result["tokens_per_s"] = tokens / result["median_s"]
        result["ms_per_step"] = result["median_s"] * 1000 / config["timed_steps"]
    report = {"config": config, "timed_tokens": tokens, "results": results}
    save(folder, report, title, [
        ("tokens_per_s", "Valid tokens / second", ",.0f"),
        ("peak_mib", "Peak allocation (MiB)", ".1f"),
        ("ms_per_step", "Time per update (ms)", ".2f"),
    ])
