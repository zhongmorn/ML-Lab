import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, StrMethodFormatter


def plot_scaling(report, path):
    rows = report["results"]
    colors = {"B": "#334966", "L": "#2876A8", "D": "#B85926", "H": "#087A6D"}
    fig, (axes, curves) = plt.subplots(2, 3, figsize=(12.5, 7.8), layout="constrained")
    metrics = [("tokens_per_s", "Valid tokens / second", ",.0f"),
               ("peak_mib", "Peak tensor memory (MiB)", ".1f"),
               ("validation", "Final validation loss", ".4f")]
    for ax, (key, label, fmt) in zip(axes, metrics):
        values = [r[key][-1] if key == "validation" else r[key] for r in rows.values()]
        bars = ax.barh(list(rows), values, color=[colors[n[0]] for n in rows], height=0.66)
        ax.bar_label(bars, labels=[format(x, fmt) for x in values], padding=4, fontsize=9)
        ax.set_title(label, loc="left", fontsize=12, weight="bold", pad=10)
        ax.set(xlim=(0, max(values)*1.34))
        ax.invert_yaxis()
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#DFE6EE")
        if key == "tokens_per_s":
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            ax.locator_params(axis="x", nbins=3)
    # 每个小图只改变一项。纵轴用对数刻度，方便看清损失下降的后半段。
    for ax, (key, title) in zip(curves, [("L", "Depth"), ("D", "Width"), ("H", "Heads")]):
        labels = ["Base", *[n for n in rows if n.startswith(key)]]
        for i, name in enumerate(labels):
            ax.plot(report["eval_steps"], rows[name]["validation"], label=name,
                    color=colors[name[0]], lw=2, ls="--" if i == 1 else "-",
                    marker="o" if i == 0 else "s" if i == 1 else "^", markersize=4)
        ax.set_title(f"{title}  /  validation loss", loc="left", weight="bold", pad=10)
        ax.set_yscale("log")
        ax.set_xticks(report["eval_steps"][::2] + [report["eval_steps"][-1]])
        ax.set_yticks([0.3, 0.5, 1, 2, 4, 6], labels=["0.3", "0.5", "1", "2", "4", "6"])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("Training updates")
        ax.grid(color="#DFE6EE")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="upper right")
    fig.suptitle("Transformer   /   L = layers     D = width     H = heads", weight="bold",
                 color="#183654", fontsize=14)
    fig.savefig(path, dpi=160)
    plt.close(fig)
