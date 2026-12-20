import json
from pathlib import Path

import torch

from run.data import load_data
from run.train import run_experiment
from tools.plot import plot_examples, plot_results


ROOT = Path(__file__).resolve().parent


def main():
    torch.set_num_threads(4)
    config = json.loads((ROOT / "run/configs.json").read_text(encoding="utf-8"))
    datasets = load_data(config)
    report = run_experiment(datasets, config)

    # 各组共用一份记录和两张图。
    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    (output / "results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    plot_results(report, output / "training.png")
    plot_examples(report, datasets[2][0], output / "examples.png")


if __name__ == "__main__":
    main()
