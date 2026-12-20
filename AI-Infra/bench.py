"""单卡实验共用的计时、显存统计和出图代码。"""
import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
TRANSFORMER = ROOT.parent / "Deep-Learning" / "04.Transformer"
sys.path.insert(0, str(TRANSFORMER))


def setup():
    if not torch.cuda.is_available():
        raise RuntimeError("请在安装了 CUDA 版 PyTorch 的环境中运行，例如 conda run -n RL python main.py")
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(2)
    print(f"{torch.cuda.get_device_name()} | PyTorch {torch.__version__}", flush=True)


def measure(work):
    # 两端同步，等待 GPU 真正完成。显存统计只涵盖当前进程的 PyTorch 张量。
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    work()
    torch.cuda.synchronize()
    seconds = perf_counter() - start
    peak_mib = torch.cuda.max_memory_allocated() / 1024**2
    return seconds, peak_mib


def summarize(trials):
    # 保留各次耗时，让用户能看到同一台机器上的波动。
    times = [trial[0] for trial in trials]
    return {"times_s": times, "median_s": median(times),
            "peak_mib": max(trial[1] for trial in trials)}


def write_results(folder, report):
    output = folder / "output"
    output.mkdir(exist_ok=True)
    report.update(gpu=torch.cuda.get_device_name(), torch=torch.__version__)
    (output / "results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return output


def save(folder, report, title, panels):
    output = write_results(folder, report)

    # 每种颜色对应一个实验条件，数值直接标在柱顶。
    rows = report["results"]
    colors = ["#3A6299", "#078575", "#C96B30", "#795698"]
    if "cache" in next(iter(rows.values())):
        colors = [colors[int(row["cache"])] for row in rows.values()]
    width = 13 if len(rows) == 4 and len(panels) == 3 else 11
    fig, axes = plt.subplots(1, len(panels), figsize=(width, 4.1), layout="constrained")
    for ax, (metric, label, fmt) in zip(axes, panels):
        values = [result[metric] for result in rows.values()]
        bars = ax.bar(list(rows), values, width=0.6, color=colors)
        ax.bar_label(bars, labels=[format(v, fmt) for v in values], padding=4, weight="bold")
        ax.set_title(label, loc="left", fontsize=12, pad=10)
        ax.set_ylim(0, max(values) * 1.24)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DFE6EE")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{title}  /  {report['gpu']}", weight="bold", fontsize=14, color="#183654")
    fig.savefig(output / "comparison.png", dpi=155)
    plt.close(fig)
    print(output, flush=True)
