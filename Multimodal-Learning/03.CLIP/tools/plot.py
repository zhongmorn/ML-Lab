import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


NAMES = {
    "baseline": "ResNet-18 + TF-IDF",
    "dropout_image": "Baseline + image dropout",
    "dropout_text": "Baseline + text dropout",
    "dropout_both": "Baseline + dropout on both",
    "centered": "Baseline, centered",
    "resnet50": "ResNet-50 + TF-IDF",
    "minilm": "ResNet-18 + MiniLM",
    "resnet50_minilm": "ResNet-50 + MiniLM",
    "clip_frozen": "CLIP frozen",
    "clip_frozen_corrected": "Frozen + score correction",
    "clip_tuned": "CLIP with trained projections",
    "clip_tuned_corrected": "Trained + score correction",
}


def plot_results(report, path):
    # 两个方向使用同一刻度，数值为测试集 R@5。标出按验证集选中的一行。
    groups = report["experiments"]
    height = max(3.5, 1.55 + 0.53 * len(groups))
    fig, axes = plt.subplots(1, 2, figsize=(11.6, height), sharey=True)
    fig.subplots_adjust(left=0.244, right=0.985, top=0.87, bottom=max(0.13, 0.55 / height), wspace=0.08)
    directions = [("image_to_text", "Photo to caption", "#176F75"),
                  ("text_to_image", "Caption to photo", "#355C9C")]
    for ax, (key, title, color) in zip(axes, directions):
        for i, (group, result) in enumerate(groups.items()):
            stats = result["summary"][key]
            value = stats["R@5"]
            if group == report["selected"]:
                ax.axhspan(i - 0.48, i + 0.48, color="#E7F2EA", zorder=0)
            ax.barh(i, value, height=0.48, color=color)
            ax.text(value + 2, i, f"{value:.2f}%", ha="left", va="center",
                    fontsize=9, weight="bold" if group == report["selected"] else "normal")
        ax.set_title(title, loc="left", fontsize=13, weight="bold", pad=10, color=color)
        ax.set(xlim=(0, 118), xticks=range(0, 101, 20), ylim=(len(groups) - 0.4, -0.6))
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.18)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
    axes[0].set_yticks(range(len(groups)), [NAMES[group] for group in groups])
    axes[0].get_yticklabels()[list(groups).index(report["selected"])].set_weight("bold")
    fig.text(0.02, 0.93, "Flickr8k   /   Test R@5", fontsize=13, weight="bold", color="#1F3348")
    fig.text(0.02, 0.025, "Each query counts once. The highlighted model was selected on validation data.",
             fontsize=9, color="#475868")
    fig.savefig(path, dpi=165)
    plt.close(fig)


def plot_validation(groups, path):
    # 完整对照先看原模型的训练与验证差异。只跑 CLIP 时保留选参图。
    compare = "baseline" in groups and "dropout_both" in groups
    rows = 2 if compare else 1
    fig, panels = plt.subplots(rows, 2, figsize=(11.2, 4.1 * rows), squeeze=False,
                               layout="constrained", gridspec_kw={"width_ratios": [1, 1.35]})
    if compare:
        loss_ax, recall_ax = panels[0]
        for key, label, color in [("baseline", "Baseline", "#355C9C"),
                                  ("dropout_both", "Dropout on both", "#18766C")]:
            histories = [run["history"] for run in groups[key]["runs"]]
            for ax, metric in [(loss_ax, "loss"), (recall_ax, "val_r5")]:
                curves = [[e[metric] for e in history] for history in histories]
                values = np.mean(curves, axis=0)
                ax.plot(range(1, len(values) + 1), values, label=label, color=color, lw=2)

        loss_ax.set_title("ResNet-18 + TF-IDF: training", loc="left", weight="bold", pad=10)
        loss_ax.set_ylabel("Contrastive loss")
        recall_ax.set_title("ResNet-18 + TF-IDF: validation", loc="left", weight="bold", pad=10)
        recall_ax.set_ylabel("Bidirectional R@5 (%)")
        for ax in (loss_ax, recall_ax):
            ax.set_xlabel("Epoch")
            ax.legend(frameon=False, fontsize=9)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=0.17)

    # 左侧比较学习率和温度，右侧标出各次训练选中的轮次。
    heat, curve = panels[-1]
    group = groups["clip_tuned"]
    trials = group["trials"]
    rates = sorted({trial["learning_rate"] for trial in trials})
    temps = sorted({trial["temperature"] for trial in trials})
    grid = np.zeros((len(rates), len(temps)))
    for trial in trials:
        i = rates.index(trial["learning_rate"])
        j = temps.index(trial["temperature"])
        grid[i, j] = trial["val_r5"]

    heat.imshow(grid, cmap="Blues", aspect="auto")
    heat.set_xticks(range(len(temps)), [str(t) for t in temps])
    heat.set_yticks(range(len(rates)), [f"{lr:.0e}" for lr in rates])
    heat.set(xlabel="Temperature", ylabel="Learning rate")
    heat.set_title("CLIP: mean validation R@5", loc="left", weight="bold", pad=10)
    for (i, j), score in np.ndenumerate(grid):
        heat.text(j, i, f"{score:.2f}%", ha="center", va="center", fontsize=11,
                  color="white" if score > (grid.min() + grid.max()) / 2 else "#18344A")
    row, col = np.unravel_index(grid.argmax(), grid.shape)
    heat.add_patch(plt.Rectangle((col - 0.49, row - 0.49), 0.98, 0.98, fill=False,
                                 lw=2.5, edgecolor="#E49A3A"))

    for run in group["runs"]:
        epochs = [entry["epoch"] for entry in run["history"]]
        scores = [entry["val_r5"] for entry in run["history"]]
        label = f"Seed {run['seed']}  /  epoch {run['best_epoch']}"
        line, = curve.plot(epochs, scores, linewidth=1.7, label=label)
        curve.scatter(run["best_epoch"], run["best_r5"], color=line.get_color(), s=48, zorder=3)
    curve.set_title("CLIP: selected settings by seed", loc="left", weight="bold", pad=10)
    curve.set(xlabel="Epoch", ylabel="Bidirectional R@5 (%)")
    curve.grid(alpha=0.17)
    curve.spines[["top", "right"]].set_visible(False)
    curve.legend(frameon=False, loc="best", fontsize=9)
    fig.savefig(path, dpi=165)
    plt.close(fig)
