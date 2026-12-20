"""CUDA C++ 和 Triton 共用 PyTorch 分配的连续 FP32 矩阵。"""
from functools import lru_cache
from math import ceil
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl
from cuda.core import LaunchConfig, Program, ProgramOptions, Stream, launch


@lru_cache
def cuda_module(tile):
    # NVRTC 针对当前 GPU 编译 .cu，每种块边长只编译一次。
    major, minor = torch.cuda.get_device_capability()
    options = ProgramOptions(arch=f"sm_{major}{minor}", define_macro=("TILE", str(tile)))
    source = Path(__file__).with_name("matmul.cu").read_text(encoding="utf-8")
    return Program(source, "c++", options).compile("cubin")


def cuda_runner(a, b, c, tile, name="tiled"):
    # grid 覆盖全部输出块。寄存器分块版用 128 个线程计算 64 × 64 个输出。
    m, k = a.shape
    n = b.shape[1]
    grid = (ceil(n / tile), ceil(m / tile))
    threads = (16, 8) if name == "register_tile" else (tile, tile)
    config = LaunchConfig(grid=grid, block=threads)
    kernel = cuda_module(tile).get_kernel(name)
    stream = Stream.from_handle(torch.cuda.current_stream().cuda_stream)
    args = a.data_ptr(), b.data_ptr(), c.data_ptr(), np.int32(m), np.int32(k), np.int32(n)

    def run():
        launch(stream, config, kernel, *args)
        return kernel

    return run


@triton.jit
def triton_matmul(A, B, C, M, K, N, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # 一个程序处理 BM 行、BN 列。行列向量广播后得到整块的地址。
    rows = tl.program_id(1) * BM + tl.arange(0, BM)
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    # 沿公共维 K 分段，每轮把两个输入块的乘积加到输出块。
    for base in range(0, K, BK):
        ks = base + tl.arange(0, BK)
        a_idx = rows[:, None] * K + ks[None, :]
        b_idx = ks[:, None] * N + cols[None, :]
        a = tl.load(A + a_idx, (rows[:, None] < M) & (ks[None, :] < K), other=0.0)
        b = tl.load(B + b_idx, (ks[:, None] < K) & (cols[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc, input_precision="ieee")

    # 最后一块可能越界，只写回有效位置。
    c_idx = rows[:, None] * N + cols[None, :]
    tl.store(C + c_idx, acc, (rows[:, None] < M) & (cols[None, :] < N))


def triton_runner(a, b, c, tile, bk, warps):
    m, k = a.shape
    n = b.shape[1]
    grid = (ceil(n / tile), ceil(m / tile))
    return lambda: triton_matmul[grid](a, b, c, m, k, n, tile, tile, bk,
                                       num_warps=warps, num_stages=2)
