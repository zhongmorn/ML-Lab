import matplotlib.pyplot as plt


def plot_attention(report, path):
    rows = report["results"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), layout="constrained")
    metrics = [("ms_per_step", "Forward + backward (ms)", ".3f"),
               ("extra_peak_mib", "Additional peak memory (MiB)", ".2f")]
    for ax, (key, title, fmt) in zip(axes, metrics):
        for name, offset, color in [("Explicit", -0.2, "#3A6299"), ("SDPA", 0.2, "#078575")]:
            values = [row[name][key] for row in rows.values()]
            bars = ax.bar([i + offset for i in range(len(rows))], values, width=0.37,
                          color=color, label=name)
            ax.bar_label(bars, labels=[format(v, fmt) for v in values], padding=3, fontsize=9)
        ax.set_xticks(range(len(rows)), list(rows))
        ax.set_xlabel("Sequence length")
        ax.set_title(title, loc="left", weight="bold", pad=10)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.14)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DFE6EE")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="upper left")
    fig.suptitle(f"Causal attention   /   BF16   /   {report['gpu']}", weight="bold",
                 fontsize=14, color="#183654")
    fig.savefig(path, dpi=160)
    plt.close(fig)
