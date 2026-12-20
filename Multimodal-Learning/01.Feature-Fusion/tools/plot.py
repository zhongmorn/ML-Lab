from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


STYLES = {
    "image": ("Upper half", "#3767AD"),
    "attributes": ("Attributes", "#A26921"),
    "fusion": ("Fusion", "#008477"),
    "full": ("Full image", "#7256AA"),
    "shuffled": ("Shuffled", "#A65356"),
}


def plot_results(report, path):
    # 左侧放大上半图与融合的差异，右侧同时展示其余对照组。
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.6, 4.5), layout="constrained")
    for row, (mode, (name, color)) in enumerate(STYLES.items()):
        if mode in ("image", "fusion"):
            histories = [r["models"][mode]["history"] for r in report["runs"]]
            scores = [mean(x["val_accuracy_pct"] for x in group) for group in zip(*histories)]
            style = "o--" if mode == "image" else "s-"
            left.plot(range(1, len(scores) + 1), scores, style, color=color, lw=2, ms=5, label=name)
        stats = report["summary"][mode]
        score = stats["mean_pct"]
        right.barh(name, score, color=color, height=0.57, xerr=stats["std_pct"], capsize=3)
        right.text(score + 2, row, f"{score:.2f}%", va="center", fontweight="bold", color=color)

    left.set(xlabel="Epoch", ylabel="Accuracy (%)")
    left.xaxis.set_major_locator(MaxNLocator(integer=True))
    left.legend(loc="lower right", frameon=False)
    right.invert_yaxis()
    right.set(xlabel="Accuracy (%)", xlim=(0, 106))
    for ax, title, axis in [(left, "Validation accuracy", "y"), (right, "Test accuracy", "x")]:
        ax.set_title(title, loc="left", pad=10, fontweight="bold", fontsize=14, color="#17304A")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis=axis, color="#DDE4EB", lw=0.8)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_examples(report, images, path):
    # 原图只供读者查看。上半图和三个属性才是融合网络的输入。
    cases = {"corrected": "Corrected", "regressed": "Regressed",
             "both_correct": "Both right", "both_wrong": "Both wrong"}
    examples = report["examples"]
    rows = len(examples)
    fig, ax = plt.subplots(figsize=(12, 1.1 * rows + 0.72), layout="constrained")
    ax.set(xlim=(0, 12), ylim=(0, rows + 0.48))
    ax.axis("off")
    columns = [0.81, 2.13, 3.23, 4.47, 5.77, 7.07, 8.43, 9.95, 11.32]
    headings = ["Outcome", "Original", "Visible", "Lower", "Center", "Bottom",
                "True class", "Upper only", "Fusion"]
    for x, name in zip(columns, headings):
        ax.text(x, rows + 0.26, name, ha="center", va="center", weight="bold", color="#17304A")
    for row, item in enumerate(examples):
        y = rows - row - 0.5
        ax.axhline(y + 0.5, color="#D7E1E8", lw=0.8)
        ax.text(columns[0], y, f"{cases[item['case']]}\n#{item['index']}", ha="center",
                va="center", linespacing=1.55, color="#314C66")
        image = images[item["index"]]
        visible = image.clone()
        visible[14:] = 0
        for x, view in zip(columns[1:3], (image, visible)):
            ax.imshow(view, extent=(x - 0.39, x + 0.39, y - 0.39, y + 0.39),
                      interpolation="nearest", cmap="gray", vmin=0, vmax=1, aspect="auto")
        for x, level, ratio in zip(columns[3:6], item["attributes"], item["coverage"]):
            ax.text(x, y, f"{level.title()}\n{ratio:.1%}", ha="center", va="center",
                    color="#283D51", linespacing=1.55)
        ax.text(columns[6], y, item["label"], ha="center", va="center", color="#17304A")
        for x, mode in zip(columns[7:], ("image", "fusion")):
            guess = item["predictions"][mode]
            color = "#007565" if guess == item["label"] else "#B0323F"
            ax.text(x, y, guess, ha="center", va="center", weight="bold", color=color)
    fig.savefig(path, dpi=160)
    plt.close(fig)
