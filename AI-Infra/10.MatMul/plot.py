"""左侧对比所有形状的吞吐量，右侧放大首组矩阵的每轮耗时分布。"""
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np


def shape_label(shape):
    m, k, n = shape.split("x")
    return f"{m}³" if m == k == n else f"{m} × {k}\n× {n}"


def plot_results(report, path):
    data = report["results"]
    first = next(iter(data))
    names = list(data[first])
    colors = {"PyTorch": "#193B60", "CUDA": "#B95121", "Triton": "#087766"}
    palette = LinearSegmentedColormap.from_list("rate", ["#F3F7FA", "#A0DCCE", "#006457"])
    fig, (left, right) = plt.subplots(1, 2, figsize=(13.8, 6.3), width_ratios=(1.45, 1))
    fig.subplots_adjust(left=0.122, right=0.979, top=0.81, bottom=0.15, wspace=0.08)
    fig.text(0.019, 0.927, "FP32 matrix multiplication", size=18, weight="bold", color="#173653")
    fig.text(0.98, 0.93, report["gpu"], size=12, ha="right", color="#405269")

    # 同一色阶，数值越深表示有效浮点运算吞吐量越高。
    rates = np.array([[rows[name]["tflops"] for rows in data.values()] for name in names])
    left.imshow(rates, cmap=palette, vmin=0, aspect="auto")
    for (i, j), value in np.ndenumerate(rates):
        left.text(j, i, f"{value:.2f}", ha="center", va="center",
                  weight="bold" if value == rates[:, j].max() else "normal",
                  color="white" if value > 0.72 * rates.max() else "#16364B")
    left.set_xticks(range(len(data)), [shape_label(shape) for shape in data])
    left.set_yticks(range(len(names)), names)
    for label in left.get_yticklabels():
        label.set_color(colors[label.get_text().split()[0]])
        label.set_weight("bold")
    left.set_title("Throughput (TFLOP/s)  ·  higher is better", loc="left", pad=13, weight="bold")
    left.set_xlabel("M × K × N", labelpad=7)

    # 横条表示中位耗时，黑色线段表示第 25 到第 75 百分位。
    limit = 0
    for i, name in enumerate(names):
        row = data[first][name]
        value = row["median_ms"]
        q1, q3 = np.percentile(row["times_ms"], [25, 75])
        limit = max(limit, q3)
        right.barh(i, value, height=0.55, color=colors[name.split()[0]], alpha=0.85)
        right.errorbar(value, i, xerr=[[value - q1], [q3 - value]], color="#152C3D",
                       capsize=4, marker="o", markersize=4, linewidth=1.6)
        right.annotate(f"{value:.3f}", (q3, i), xytext=(7, 0), textcoords="offset points",
                       va="center", color="#132C45", weight="bold")
    right.set(xlim=(0, limit * 1.24), ylim=(len(names) - 0.5, -0.5), yticks=[])
    right.set_title(f"{first.replace('x', ' × ')}  ·  lower is better", loc="left", pad=13, weight="bold")
    right.set_xlabel("Median time (ms)  ·  whiskers show the middle 50% of trials", labelpad=10)
    right.set_axisbelow(True)
    right.grid(axis="x", color="#E1E8ED")
    for ax in (left, right):
        ax.tick_params(length=0, pad=8)
        ax.spines[:].set_visible(False)
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
