import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from benchmark import (
    BATCH_SIZE, DEFAULT_SEED, DEFAULT_STEPS, LEARNING_RATE, MODEL_CONFIG, benchmark, load_data,
)
from plot import plot_results


ROOT = Path(__file__).resolve().parent


def save_results(report):
    # Slurm 的单卡和双卡共享同一个作业目录，本地单卡数据单独保留。
    folder = ROOT / "output"
    job = os.getenv("SLURM_JOB_ID")
    if job:
        folder = folder / f"slurm-{job}"
    folder.mkdir(parents=True, exist_ok=True)
    single = folder / "single.json"
    dual = report["gpus"] == 2
    path = folder / "ddp.json" if dual else single
    image = "ddp.png" if dual else "training.png"
    reports = [report]

    # 只比较同一份 Slurm 作业中的两次测量。
    if dual and job and single.exists():
        baseline = json.loads(single.read_text(encoding="utf-8"))
        if baseline["settings"] != report["settings"]:
            raise ValueError("同一作业的两次运行必须使用相同配置。")
        reports.insert(0, baseline)
        image = "comparison.png"
        speedup = report["median"]["tokens_per_second"] / baseline["median"]["tokens_per_second"]
        report.update(speedup=speedup, efficiency=speedup / 2)
        print(f"Speedup {speedup:.3f}x | Efficiency {speedup / 2:.1%}")

    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_results(reports, folder / image)
    print(path)


def main():
    config = json.loads((ROOT / "configs.json").read_text(encoding="utf-8"))
    world_size = int(os.getenv("WORLD_SIZE", "1"))
    rank = int(os.getenv("LOCAL_RANK", "0"))
    if world_size not in (1, 2) or BATCH_SIZE % world_size:
        raise ValueError("使用一张或两张 GPU，全局批量必须能均分。")
    if not 0 < config["block_steps"] < DEFAULT_STEPS:
        raise ValueError("预热步数必须大于零且小于总步数。")
    if config["repeats"] < 1 or config["repeats"] % 2 == 0:
        raise ValueError("重复次数用正奇数，以便选取吞吐量居中的一次。")
    if torch.cuda.device_count() < world_size:
        raise RuntimeError("可用 GPU 不足，请检查 CUDA 版 PyTorch 和分配到的 GPU 数量。")

    # 单机上每个进程使用一张卡。直接启动时只在第 0 张卡训练。
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    if world_size == 2:
        dist.init_process_group("nccl")
    try:
        data = load_data()
        trials = []
        for i in range(config["repeats"]):
            result = benchmark(data, rank, world_size, device, config["block_steps"])
            trials.append(result)
            if rank == 0:
                print(f"Run {i + 1} | {result['tokens_per_second']:,.0f} tokens/s | "
                      f"{result['ms_per_step']:.3f} ms/step | loss {result['final_loss']:.6f}", flush=True)
    finally:
        if world_size == 2:
            dist.destroy_process_group()

    # 取吞吐量居中的一次，保留该次完整曲线和每次测速摘要。
    if rank == 0:
        median = sorted(trials, key=lambda r: r["tokens_per_second"])[len(trials) // 2]
        save_results({
            "gpu": torch.cuda.get_device_name(device), "gpus": world_size,
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "settings": {
                "model": MODEL_CONFIG, "steps": DEFAULT_STEPS, "global_batch": BATCH_SIZE,
                "seed": DEFAULT_SEED, "learning_rate": LEARNING_RATE, **config,
            },
            "local_batch": BATCH_SIZE // world_size,
            "windows": len(data[0]), "vocab_size": data[2],
            "runs": [{k: v for k, v in t.items() if k != "blocks"} for t in trials],
            "median": median,
        })


if __name__ == "__main__":
    main()
