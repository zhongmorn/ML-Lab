import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from run.environment import GRID_SIZE, INSTRUCTIONS


def plot_results(history, evaluations, layout, paths, path):
    fig, axes = plt.subplots(2, 2, figsize=(9, 7.5), layout="constrained")
    fig.suptitle("Multimodal DQN | RGB grid and language instruction")
    successes = np.array([row["success"] for row in history], dtype=float)
    window = min(len(successes), 50)
    rolling = np.convolve(successes, np.ones(window) / window, mode="valid")
    axes[0, 0].plot(np.arange(window, len(successes) + 1), 100 * rolling, color="#176980")
    axes[0, 0].set(xlabel="Episode", ylabel="Success (%)", ylim=(0, 105), title=f"Training (last {window} episodes)")
    axes[0, 0].grid(alpha=0.22)

    order = ("before", "full", "no_image", "fixed_text")
    rates = [100 * evaluations[key]["successes"] / evaluations[key]["episodes"] for key in order]
    bars = axes[0, 1].bar(
        ("Before", "Full input", "No image", "Fixed text"), rates, color=("#929AA4", "#176980", "#BD762B", "#BD762B")
    )
    axes[0, 1].bar_label(bars, fmt="%.1f%%")
    axes[0, 1].set(ylabel="Success (%)", ylim=(0, 112), title="Held-out layouts")

    start, red, blue = layout
    for goal, (axis, trajectory, instruction) in enumerate(zip(axes[1], paths, INSTRUCTIONS)):
        coords = np.asarray(trajectory)
        color = ("#C13C45", "#2859B7")[goal]
        axis.plot(coords[:, 1], coords[:, 0], color=color, lw=2, zorder=2, alpha=0.8)
        axis.scatter(red[1], red[0], c="#C13C45", s=130, marker="s", zorder=3, label="Red")
        axis.scatter(blue[1], blue[0], c="#2859B7", s=130, marker="s", zorder=3, label="Blue")
        axis.scatter(start[1], start[0], c="#28855A", s=90, zorder=4, label="Start")
        axis.scatter(coords[-1, 1], coords[-1, 0], c="white", edgecolors="#222B35", s=30, zorder=5)
        axis.set(
            title=instruction,
            xlim=(-0.5, GRID_SIZE - 0.5),
            ylim=(GRID_SIZE - 0.5, -0.5),
            xticks=np.arange(GRID_SIZE),
            yticks=np.arange(GRID_SIZE),
            aspect="equal",
        )
        axis.grid(alpha=0.22)
    fig.savefig(path, dpi=150)
    plt.close(fig)
