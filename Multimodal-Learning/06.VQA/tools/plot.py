import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_results(report, samples, path):
    fig = plt.figure(figsize=(11.8, 5.1), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.6])
    for i, sample in enumerate(samples):
        ax = fig.add_subplot(grid[i, 0])
        ax.imshow(sample.permute(1, 2, 0), interpolation="nearest")
        ax.set_title(["Equal widths", "Same heights, new widths"][i], loc="left", weight="bold")
        ax.set_xticks([])
        ax.set_yticks([26.5, 20.5, 14.5, 8.5, 2.5], [1, 3, 5, 7, 9])
        ax.set_ylabel("Height")

    ax = fig.add_subplot(grid[:, 1])
    for method, label, shift, color in (("area", "Count pixels", -0.18, "#41628E"),
                                        ("height", "Count occupied rows", 0.18, "#127A70")):
        values = [report["test"][case + "_" + method]["all_pct"] for case in ("fixed", "varied")]
        rects = ax.bar([shift, 1 + shift], values, width=0.34, color=color, label=label)
        ax.bar_label(rects, fmt="%.2f%%", padding=5)
    ax.set_xticks([0, 1], ["Equal widths", "Varied widths"])
    ax.set(ylabel="Accuracy (%)", ylim=(0, 124), yticks=range(0, 101, 20))
    ax.set_title("Which bar is taller?", loc="left", weight="bold")
    ax.legend(loc="upper center", ncols=2, frameon=False)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    example = report["example"]
    answer = "Yes" if example["truth"] else "No"
    ax.set_xlabel(f"Is red taller than blue?   {answer}     /     Varied widths, P(yes)\n"
                  f"Pixels  {example['area_probability']:.2%}      Rows  {example['height_probability']:.2%}",
                  labelpad=14)
    fig.savefig(path, dpi=155)
    plt.close(fig)
