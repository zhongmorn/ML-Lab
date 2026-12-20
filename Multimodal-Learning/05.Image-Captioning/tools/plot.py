import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_results(report, samples, path):
    # 同一批同色场景，逐张对照目标句和两组模型的预测。
    fig = plt.figure(figsize=(12, 6.1))
    grid = fig.add_gridspec(4, 3, width_ratios=[1.4, 0.43, 1.8], hspace=0.25, wspace=0.18)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.87, bottom=0.12)
    curve = fig.add_subplot(grid[:, 0])
    for key, label, color in (("different_only", "Different colors only", "#426793"),
                              ("all_colors", "All color pairs", "#177F70")):
        history = report[key]["history"]
        epochs = [row["epoch"] for row in history]
        scores = [row["exact_pct"] for row in history]
        curve.plot(epochs, scores, label=label, color=color, marker="o", markersize=4)
    curve.set(ylim=(0, 106), xlabel="Epoch", ylabel="Exact captions (%)")
    curve.set_title("Validation  /  different colors", loc="left", weight="bold", pad=12)
    curve.legend(loc="lower right", frameon=False)
    curve.spines[["right", "top"]].set_visible(False)
    curve.set_axisbelow(True)
    curve.grid(axis="y", alpha=0.2)

    for i, sample in enumerate(samples):
        image = fig.add_subplot(grid[i, 1])
        image.imshow(sample.permute(1, 2, 0))
        image.axis("off")
        lines = fig.add_subplot(grid[i, 2])
        lines.axis("off")
        if i == 0:
            lines.set_title("Same-color examples", loc="left", weight="bold", pad=12)
        target = report["targets"][i]
        lines.text(0, 0.78, "Target", weight="bold", fontsize=10)
        lines.text(0.26, 0.78, target, weight="bold", fontsize=10)
        for y, key, label in ((0.47, "different_only", "Different only"), (0.16, "all_colors", "All pairs")):
            text = report[key]["predictions"][i]
            lines.text(0, y, label, color="#46586D", fontsize=9)
            lines.text(0.26, y, text, color="#137568" if text == target else "#B94738", fontsize=10)
    fig.savefig(path, dpi=150)
    plt.close(fig)
