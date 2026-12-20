import torch

from .data import draw_pairs
from .model import DigitMatcher, contrastive_loss


@torch.no_grad()
def evaluate(model, pairs):
    model.eval()
    d_pos, d_neg = model(*pairs[:3])
    correct = (d_pos < d_neg).sum().item()
    return {
        "correct": correct, "total": len(d_pos),
        "accuracy_pct": 100 * correct / len(d_pos),
        "mean_positive": d_pos.mean().item(), "mean_negative": d_neg.mean().item(),
    }, (d_pos, d_neg)


def run_experiment(data, config):
    train, val, test = data
    generator = torch.Generator().manual_seed(config["seed"])
    # 固定两份评估候选图，训练候选图每轮重抽。
    val_pairs = draw_pairs(val, generator)
    test_pairs = draw_pairs(test, generator)
    model = DigitMatcher()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    before, _ = evaluate(model, test_pairs)
    history = []

    for epoch in range(1, config["epochs"] + 1):
        model.train()
        audio, pos, neg, _ = draw_pairs(train, generator)
        total = 0.0
        for ids in torch.randperm(len(audio), generator=generator).split(config["batch_size"]):
            d_pos, d_neg = model(audio[ids], pos[ids], neg[ids])
            loss = contrastive_loss(d_pos, d_neg, config["margin"])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(ids)
        metrics, _ = evaluate(model, val_pairs)
        history.append({"epoch": epoch, "loss": total / len(audio), **metrics})
        print(f"Epoch {epoch:2d} | validation {metrics['accuracy_pct']:.1f}%")

    after, distances = evaluate(model, test_pairs)
    examples = []
    # 每个数字取测试集的第一段录音，保留正负图的实际距离。
    for digit in range(10):
        i = torch.where(test[1] == digit)[0][0]
        examples.append({"digit": digit, "other": test_pairs[3][i].item(),
                         "d_pos": distances[0][i].item(), "d_neg": distances[1][i].item()})
    print("Test", after)
    return {"config": config, "before": before, "history": history,
            "test": after, "examples": examples}, distances
