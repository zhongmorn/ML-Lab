import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run.data import ROWS, COLS


def plot_results(report, samples, path):
    test = report["test"]
    example = test["first_grid"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1, 1.25]})
    grid, heat, bars = axes
    grid.imshow(samples.view(3, 3, 8, 8).permute(0, 2, 1, 3).reshape(24, 24), cmap="gray")
    for edge in [7.5, 15.5]:
        grid.axhline(edge, color="white", lw=1.2)
        grid.axvline(edge, color="white", lw=1.2)
    grid.add_patch(plt.Rectangle((15.5, 15.5), 7.9, 7.9, fill=False, lw=3, color="#F49D39"))
    grid.set_xticks([3.5, 11.5, 19.5], COLS)
    grid.set_yticks([3.5, 11.5, 19.5], ROWS)
    grid.set_title("Query  /  bottom right", loc="left", weight="bold")

    weights = example["bottom_right_weights"]
    heat.imshow([weights[i:i+3] for i in (0, 3, 6)], cmap="Blues", vmin=0, vmax=1)
    heat.set_xticks(range(3), COLS)
    heat.set_yticks(range(3), ROWS)
    for i, p in enumerate(weights):
        heat.text(i % 3, i // 3, f"{p:.2%}", ha="center", va="center",
                  color="white" if p > 0.5 else "#172D48")
    heat.set_title(f"Attention  /  predicted {example['prediction'][-1]}", loc="left", weight="bold")

    values = [test[k] for k in ("seen_pct", "bottom_right_pct", "no_position_pct", "shifted_pct")]
    rects = bars.barh(["Seen queries", "Bottom right", "No positions", "Shifted queries"],
                      values, color=["#137C79", "#355F9B", "#C47D34", "#944E4D"], height=0.55)
    bars.bar_label(rects, fmt="%.2f%%", padding=4, fontsize=9)
    bars.invert_yaxis()
    bars.set(xlim=(0, 128), xticks=[0, 25, 50, 75, 100], xlabel="Digit accuracy (%)")
    bars.set_title("Test accuracy", loc="left", weight="bold")
    bars.spines[["right", "top"]].set_visible(False)
    bars.grid(axis="x", alpha=0.2)
    bars.set_axisbelow(True)
    fig.savefig(path, dpi=155)
    plt.close(fig)
