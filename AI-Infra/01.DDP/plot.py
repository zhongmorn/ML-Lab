import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter


def plot_results(reports, path):
    # 左图包含预热阶段的损失，右图仅展示预热后的有效词元吞吐量。
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    for report, color in zip(reports, ["#185C99", "#C65020"]):
        blocks = report["median"]["blocks"]
        label = "1 GPU" if report["gpus"] == 1 else "2 GPUs · DDP"
        left.plot([b["step"] for b in blocks], [b["loss"] for b in blocks],
                  "o-", color=color, label=label, lw=2, ms=4)
        rate = report["median"]["tokens_per_second"]
        right.plot([b["step"] for b in blocks[1:]], [b["tokens_per_second"] for b in blocks[1:]],
                   "o-", color=color, label=f"{label}   {rate:,.0f} tokens/s", lw=2, ms=4)
        right.axhline(rate, color=color, ls="--", alpha=0.55)
    for ax, title, ylabel in [(left, "Training loss", "Cross-entropy per token"),
                              (right, "Throughput after warm-up", "Valid tokens / second")]:
        ax.set_title(title, loc="left", fontweight="bold", fontsize=13, pad=12)
        ax.set(xlabel="Optimizer step", ylabel=ylabel)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False, loc="upper right" if ax == left else "lower right")
    right.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    fig.suptitle(f"Transformer   /   {reports[0]['gpu']}   /   batch {reports[0]['settings']['global_batch']}",
                 fontsize=14, fontweight="bold", color="#162C45")
    fig.savefig(path, dpi=160)
    plt.close(fig)
