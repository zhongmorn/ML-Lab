import json
from pathlib import Path

import torch

from run.train import run_experiment
from tools.plot import plot_results


ROOT = Path(__file__).resolve().parent


def main():
    config = json.loads((ROOT / "run/configs.json").read_text(encoding="utf-8"))
    torch.set_num_threads(4)
    report, samples = run_experiment(config)

    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    plot_results(report, samples, output / "training.png")


if __name__ == "__main__":
    main()
