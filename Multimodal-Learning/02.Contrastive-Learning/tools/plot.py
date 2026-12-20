import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_results(report, distances, path):
    # 验证曲线与测试距离分布用不同的说话人计算。
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    history = report["history"]
    left.plot([x["epoch"] for x in history], [x["accuracy_pct"] for x in history],
              "o-", color="#126A88", ms=4)
    left.axhline(50, ls="--", color="#9C6838", label="Random choice")
    left.set(xlabel="Epoch", ylabel="Correct choices (%)", ylim=(0, 100))
    left.legend(loc="lower right", frameon=False)
    for values, label, color in zip(distances, ("Same digit", "Different digit"), ("#137C79", "#D26A36")):
        right.hist(values.numpy(), bins=32, range=(0, 2), color=color, alpha=0.72, label=label)
    right.set(xlabel="Euclidean distance", ylabel="Pairs")
    right.legend(frameon=False)
    for ax, title in [(left, "Validation   /   two choices"), (right, "Test   /   audio to image")]:
        ax.set_title(title, loc="left", fontweight="bold", pad=12)
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
    fig.savefig(path, dpi=160)
    plt.close(fig)
