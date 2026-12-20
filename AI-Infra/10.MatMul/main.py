"""用同一组 FP32 输入和输出缓冲区，对照 PyTorch、CUDA C++ 和 Triton。"""
import json
import sys
from pathlib import Path
from statistics import median

import torch
import triton

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from bench import setup, write_results
from kernels import cuda_runner, triton_runner
from plot import plot_results


def implementations(a, b, c, config):
    # torch.mm 和两个手写实现都直接写同一块显存。
    runs = {
        "PyTorch": lambda: torch.mm(a, b, out=c),
        "CUDA plain": cuda_runner(a, b, c, 16, "naive"),
    }
    for tile in config["cuda_tiles"]:
        runs[f"CUDA {tile}"] = cuda_runner(a, b, c, tile)
    runs["CUDA reg"] = cuda_runner(a, b, c, 64, "register_tile")
    for option in config["triton"]:
        tile, warps = option["tile"], option["warps"]
        runs[f"Triton {tile}/{warps}w"] = triton_runner(a, b, c, tile, config["triton_k"], warps)
    return runs


def capture(run, config):
    # 预热和即时编译在计时前完成。每次回放同一串矩阵乘法，减少 Python 调用的干扰。
    kernel = run()
    for _ in range(config["warmup"]):
        run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        for _ in range(config["calls_per_graph"]):
            run()
    return graph, kernel


def check(graph, c, reference):
    # 预填 NaN 检查漏写，再逐元素核对回放结果。FP64 参考计算不计时。
    c.fill_(float("nan"))
    graph.replay()
    result = c.double()
    torch.testing.assert_close(result, reference, rtol=1e-4, atol=1e-3)
    error = result - reference
    return {
        "max_abs_error": error.abs().max().item(),
        "relative_l2": (error.norm() / reference.norm()).item(),
        "times_ms": [],
    }


def benchmark(shape, config):
    m, k, n = shape
    a = torch.randn(m, k, device="cuda", dtype=torch.float32)
    b = torch.randn(k, n, device="cuda", dtype=torch.float32)
    c = torch.empty((m, n), device="cuda", dtype=torch.float32)
    reference = a.double() @ b.double()

    runs = implementations(a, b, c, config)
    graphs, rows = {}, {}
    for name, run in runs.items():
        graphs[name], kernel = capture(run, config)
        rows[name] = check(graphs[name], c, reference)
        # 记录编译器实际分配的资源，观察分块大小对每个线程的影响。
        if name.startswith("CUDA"):
            attrs = kernel.attributes
            rows[name].update(registers=attrs.num_regs, shared_bytes=attrs.shared_size_bytes)
        if name.startswith("Triton"):
            rows[name].update(registers=kernel.n_regs, shared_bytes=kernel.metadata.shared,
                              spills=kernel.n_spills)

    # 轮换出场顺序。两个 CUDA 事件与矩阵乘法在同一条 GPU 队列上执行。
    names = list(runs)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for repeat in range(config["rounds"]):
        first = repeat % len(names)
        for name in names[first:] + names[:first]:
            start.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            ms = start.elapsed_time(end) / config["calls_per_graph"]
            rows[name]["times_ms"].append(ms)

    # 使用有效矩阵尺寸计算吞吐量，边缘补零不增加有效运算量。
    for name, row in rows.items():
        ms = median(row["times_ms"])
        row["median_ms"] = ms
        row["tflops"] = 2 * m * k * n / (ms * 1e9)
        row["relative_to_torch"] = rows["PyTorch"]["median_ms"] / ms
        print(f"  {name:12} {ms:8.4f} ms  {row['tflops']:6.2f} TFLOP/s  "
              f"relative error {row['relative_l2']:.2e}", flush=True)
    return rows


def main():
    setup()
    config = json.loads((ROOT / "configs.json").read_text(encoding="utf-8"))
    torch.manual_seed(config["seed"])
    results = {}
    # 计算图在非默认流上捕获，三个实现共享该流和 PyTorch 张量。
    with torch.cuda.stream(torch.cuda.Stream()):
        for shape in config["shapes"]:
            label = "x".join(map(str, shape))
            print(f"M x K x N = {label}", flush=True)
            results[label] = benchmark(shape, config)
    report = {"config": config, "dtype": "float32", "cuda": torch.version.cuda,
              "triton": triton.__version__, "results": results}
    output = write_results(ROOT, report)
    plot_results(report, output / "comparison.png")


if __name__ == "__main__":
    main()
