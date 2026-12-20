"""同样的查询、键和值，对比显式因果注意力和 PyTorch SDPA。"""
import json
import math
import sys
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.profiler import ProfilerActivity, profile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from bench import measure, setup, summarize, write_results
from plot import plot_attention


def explicit(q, k, v):
    # 逐行计算分数，屏蔽未来位置，再加权汇总同一行能看到的值。
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
    length = q.size(-2)
    future = torch.ones(length, length, dtype=torch.bool, device=q.device).triu(1)
    weights = scores.masked_fill(future, float("-inf")).softmax(dim=-1)
    return weights @ v


def sdpa(q, k, v):
    return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)


def forward_backward(attention, inputs, upstream):
    # 固定后一层传回的梯度。每次直接返回三个输入梯度，不向 .grad 累加。
    output = attention(*inputs)
    gradients = torch.autograd.grad(output, inputs, grad_outputs=upstream)
    return output.detach(), *gradients


def check_precision(inputs, upstream):
    # 同一份 BF16 输入转回 FP32 作参照。核对输出和三个梯度的相对误差。
    full = [x.detach().float().requires_grad_() for x in inputs]
    reference = forward_backward(explicit, full, upstream.float())
    errors = {}
    for name, attention in (("Explicit", explicit), ("SDPA", sdpa)):
        actual = forward_backward(attention, inputs, upstream)
        errors[name] = {}
        for key, a, b in zip(("output", "dq", "dk", "dv"), actual, reference):
            relative = torch.linalg.vector_norm(a.float() - b) / torch.linalg.vector_norm(b)
            errors[name][key] = relative.item()
    return errors


def backend(inputs):
    # 记录实际分派的内部算子，不根据显卡或 API 名称猜测后端。
    with profile(activities=[ProfilerActivity.CPU], acc_events=True) as prof:
        sdpa(*inputs)
    return [r.key for r in prof.key_averages() if r.key.startswith("aten::_scaled_dot_product")]


def compare_length(config, length):
    shape = (config["batch_size"], config["num_heads"], length, config["head_dim"])
    inputs = [torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
              for _ in range(3)]
    upstream = torch.randn_like(inputs[0])
    errors = check_precision(inputs, upstream)
    kernels = backend(inputs)

    def run(attention, steps):
        for _ in range(steps):
            forward_backward(attention, inputs, upstream)

    methods = [("Explicit", explicit), ("SDPA", sdpa)]
    for _, attention in methods:
        run(attention, config["warmup_steps"])
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated() / 1024**2
    trials = {name: [] for name, _ in methods}
    for repeat in range(config["repeats"]):
        order = methods if repeat % 2 == 0 else methods[::-1]
        for name, attention in order:
            elapsed, peak = measure(lambda: run(attention, config["timed_steps"]))
            trials[name].append((elapsed, peak - baseline))

    rows = {}
    for name, samples in trials.items():
        row = summarize(samples)
        row["extra_peak_mib"] = row.pop("peak_mib")
        row["ms_per_step"] = 1000 * row["median_s"] / config["timed_steps"]
        row["relative_l2"] = errors[name]
        rows[name] = row
        print(f"T={length:4} {name:8} {row['ms_per_step']:.3f} ms  "
              f"+{row['extra_peak_mib']:.2f} MiB  max relative L2 {max(errors[name].values()):.4f}")
    print("SDPA operators", kernels)
    return {"shape": shape, "operators": kernels, "baseline_mib": baseline, **rows}


def main():
    setup()
    config = json.loads((ROOT / "configs.json").read_text(encoding="utf-8"))
    torch.manual_seed(config["seed"])
    rows = {str(t): compare_length(config, t) for t in config["lengths"]}
    report = {"config": config, "dtype": "bfloat16", "results": rows}
    output = write_results(ROOT, report)
    plot_attention(report, output / "comparison.png")


if __name__ == "__main__":
    main()
