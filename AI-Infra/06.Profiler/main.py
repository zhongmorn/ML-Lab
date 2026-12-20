"""拆开一个 Transformer 训练步，定位最耗时的阶段和算子。"""
import sys
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.profiler import ProfilerActivity, profile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from bench import plt, setup, write_results
from training import CONFIG, build_model, prepare_data, validation_loss


def update(model, optimizer, batch, marks=None):
    # 四个时间点划分为前向与损失、反向传播、参数更新三段。
    x, y = batch
    if marks:
        marks[0].record()
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
    if marks:
        marks[1].record()
    loss.backward()
    if marks:
        marks[2].record()
    optimizer.step()
    if marks:
        marks[3].record()


def warmed_model(vocab_size, warmup):
    model = build_model(vocab_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"])
    for batch in warmup:
        update(model, optimizer, batch)
    torch.cuda.synchronize()
    return model, optimizer


def stage_times(model, optimizer, batches):
    # 事件记在同一条 CUDA 流上，整轮跑完再读时间，避免每段都阻塞。
    events = [[torch.cuda.Event(enable_timing=True) for _ in range(4)] for _ in batches]
    for batch, marks in zip(batches, events):
        update(model, optimizer, batch, marks)
    torch.cuda.synchronize()
    return [sum(row[i].elapsed_time(row[i + 1]) for row in events) / len(events)
            for i in range(3)]


def top_operators(model, optimizer, batches):
    # 另跑一组打开 Profiler。按 PyTorch 算子本身的 GPU 时间排名，避免重复计算子调用。
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 record_shapes=True, acc_events=True) as prof:
        for batch in batches:
            update(model, optimizer, batch)
        torch.cuda.synchronize()

    def operators(group_by_shape):
        rows = prof.key_averages(group_by_input_shape=group_by_shape)
        return [r for r in rows if r.device_type == torch.autograd.DeviceType.CPU
                and r.key.startswith("aten::") and r.self_device_time_total > 0]

    rows = operators(False)
    total = sum(r.self_device_time_total for r in rows)
    if not total:
        raise RuntimeError("未采集到算子的 GPU 时间，请检查 CUDA Profiler 支持。")
    shapes = operators(True)
    result = []
    for op in sorted(rows, key=lambda r: r.self_device_time_total, reverse=True)[:8]:
        group = max((s for s in shapes if s.key == op.key), key=lambda s: s.self_device_time_total)
        result.append({
            "name": op.key, "calls": op.count, "self_cuda_us": op.self_device_time_total,
            "share_pct": 100 * op.self_device_time_total / total,
            "top_input_shapes": [shape for shape in group.input_shapes if shape],
        })
    return total, result


def plot(report, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    stages = report["stages"]
    bars = left.barh(list(stages), [r["ms"] for r in stages.values()],
                     color=["#3872A5", "#0C8374", "#B05A28"], height=0.55)
    left.bar_label(bars, labels=[f"{s['ms']:.2f} ms  ({s['share_pct']:.1f}%)"
                                  for s in stages.values()], padding=4)
    left.set_title("Time per update  /  CUDA events", loc="left", weight="bold")
    left.set_xlim(0, max(s["ms"] for s in stages.values()) * 1.65)
    ops = report["operators"]
    bars = right.barh([r["name"].removeprefix("aten::") for r in ops],
                      [r["share_pct"] for r in ops], color="#3872A5", height=0.62)
    right.bar_label(bars, fmt="%.1f%%", padding=4)
    right.set_title("Share of ATen GPU self time  /  Profiler", loc="left", weight="bold")
    right.set_xlim(0, ops[0]["share_pct"] * 1.2)
    for ax in (left, right):
        ax.invert_yaxis()
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#DFE6EE")
    fig.suptitle(f"Transformer training   /   {report['gpu']}", weight="bold",
                 fontsize=14, color="#183654")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    setup()
    vocab_size, batches, validation = prepare_data()
    split = CONFIG["warmup_steps"]
    warmup, timed = batches[:split], batches[split:]

    # 连续测量多次，统计每步平均值。另建相同模型，只在诊断时记录输入形状。
    trials = []
    for _ in range(CONFIG["repeats"]):
        model, optimizer = warmed_model(vocab_size, warmup)
        trials.append(stage_times(model, optimizer, timed))
        loss = validation_loss(model, validation)
        del model, optimizer
    means = [sum(group) / len(group) for group in zip(*trials)]
    stages = {name: {"ms": ms, "share_pct": 100 * ms / sum(means)}
              for name, ms in zip(("Forward + loss", "Backward", "AdamW"), means)}

    model, optimizer = warmed_model(vocab_size, warmup)
    sample = timed[:4]
    total, ops = top_operators(model, optimizer, sample)
    report = {"config": CONFIG, "stages": stages, "trials_ms": trials, "validation_loss": loss,
              "profile_steps": len(sample), "aten_self_cuda_us": total, "operators": ops}
    output = write_results(ROOT, report)
    plot(report, output / "comparison.png")
    for name, stage in stages.items():
        print(f"{name:16} {stage['ms']:.2f} ms  {stage['share_pct']:.1f}%")
    for op in ops:
        print(f"{op['name']:24} {op['share_pct']:.1f}%  {op['top_input_shapes']}")


if __name__ == "__main__":
    main()
