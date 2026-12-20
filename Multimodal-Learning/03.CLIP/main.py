import json
from pathlib import Path

import torch

from run.data import load_data
from run.train import run_experiment
from tools.plot import plot_results, plot_validation


ROOT = Path(__file__).resolve().parent


def main():
    torch.set_num_threads(4)
    config = json.loads((ROOT / "run/configs.json").read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_data(config["experiments"], device)
    report = run_experiment(data, config, device)

    print("Test R@5                       Image to text   Text to image")
    for name, result in report["experiments"].items():
        metrics = result["summary"]
        print(f"{name:<30} {metrics['image_to_text']['R@5']:>10.2f}%"
              f" {metrics['text_to_image']['R@5']:>14.2f}%")

    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    plot_results(report, output / "training.png")
    if "clip_tuned" in report["experiments"]:
        plot_validation(report["experiments"], output / "validation.png")


if __name__ == "__main__":
    main()
