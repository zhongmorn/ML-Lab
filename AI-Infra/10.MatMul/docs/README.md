# MatMul｜用 CUDA 和 Triton 实现矩阵乘法
中文 | [English](README.en.md)

[矩阵乘法图解（PDF，12 页）](MatMul-Guide.pdf) · 从手算一个得分到 GPU 分块并行。

<br>

## 1. 目录

```text
10.MatMul
├── main.py             # 生成输入、检查结果、计时
├── configs.json        # 矩阵尺寸、分块大小和测量轮数
├── matmul.cu           # 朴素 CUDA、共享内存分块、寄存器分块
├── kernels.py          # 编译和启动 CUDA 内核，定义 Triton 内核
├── plot.py             # 吞吐量和耗时对比图
├── requirements.txt    # 实验依赖
└── output              # 实验结果
```

<br>

## 2. 一个输出值是怎么算出来的

[06.Profiler](../../06.Profiler/docs/README.md) 里，前馈层把每个位置的特征从 256 维扩到 1,024 维。每批 128 条文本，每条 64 个位置，展平后就是 $128\times64=8192$ 行。这里单独拿出矩阵乘法，用相同形状的随机数做对照，省去偏置、激活和反向传播。

| 矩阵 | 形状 | 在前馈层里的含义 |
| --- | --- | --- |
| $A$，代码里的 `a` | $M\times K=8192\times256$ | 每行是一个位置的输入特征 |
| $B$，代码里的 `b` | $K\times N=256\times1024$ | 每列是一个输出特征的权重 |
| $C$，代码里的 `c` | $M\times N=8192\times1024$ | 每行是变换后的特征 |

在 [main.py](../main.py) 中，PyTorch 用 `torch.mm(a, b, out=c)` 计算 $C=AB$。$K$ 是两边相同的维度。要得到第 $i$ 行、第 $j$ 列的结果，就沿着 $k$ 把 $A$ 的一行和 $B$ 的一列对应相乘再相加。

$$
C_{ij}=\sum_{k=0}^{K-1} A_{ik}B_{kj}.
$$

下面把两个 $4\times4$ 矩阵分成 $2\times2$ 的小块。下标从 0 开始，`C[1, 2]` 是第 2 行第 3 列。

| 绿色先算前两项，橙色再算后两项。蓝色是负责写回的输出块 |
| :---: |
| ![逐块计算矩阵乘法，深色格选出 5、6、7、8 和 2、1、3、1，点积为 45](tiling.png) |

$$
C_{1,2}=\underbrace{5\times2+6\times1}_{16}
       +\underbrace{7\times3+8\times1}_{29}=45.
$$

同一批输入也能算完右上角的其他三个数。先把绿色的两块相乘，再把橙色的两块相乘，最后把对应位置相加。

$$
\begin{bmatrix}4&1\\16&5\end{bmatrix}
+
\begin{bmatrix}13&10\\29&22\end{bmatrix}
=
\begin{bmatrix}17&11\\45&27\end{bmatrix}.
$$

**并行**解决“谁算哪一格”。不同线程可以同时计算不同的输出。**分块**解决“哪些数能一起读、反复用”。同一行的输出共用 $A$ 的一行，同一列的输出共用 $B$ 的一列。每块独立写回，块内沿 $K$ 逐段累加。

<br>

## 3. CUDA 如何分工

CUDA 内核是让 GPU 上许多线程共同执行的函数。[matmul.cu](../matmul.cu) 里有三种写法。[cuda_runner](../kernels.py) 用 `grid` 指定有多少个线程块，用 `block` 指定每个块有多少个线程。

### 3.1 朴素版，一个线程算一个数

```cpp
int row = blockIdx.y * blockDim.y + threadIdx.y;
int col = blockIdx.x * blockDim.x + threadIdx.x;
if (row >= M || col >= N) return;
```

`blockIdx` 是线程块的编号，`blockDim` 是块的尺寸，`threadIdx` 是块内的线程编号。`x` 管列，`y` 管行。假设沿用图中的 $2\times2$ 小块，右上角的块编号是 $(1,0)$，块内线程 $(0,1)$ 负责的就是 `row = 1`、`col = 2`。

```cpp
float sum = 0.0f;
for (int p = 0; p < K; ++p) {
    sum += A[row * K + p] * B[p * N + col];
}
C[row * N + col] = sum;
```

矩阵在显存中一行接一行存放。跳过 `row` 行 $A$，每行有 `K` 个数，所以 `A[row * K + p]` 对应 $A_{i,k}$。`p` 就是上式的 $k$。同一行的相邻线程会反复读取相同的 `A[row * K + p]`。

<br>

### 3.2 共享内存版，一块线程一起搬数据

令 $T$ 是 `TILE`，也是正方形输出块的边长。`cuda_module` 编译时传入这个值。每块使用 $T^2$ 个线程。需要的块数沿列、行分别向上取整。

$$
G_x=\left\lceil\frac{N}{T}\right\rceil,\qquad
G_y=\left\lceil\frac{M}{T}\right\rceil.
$$

[cuda_runner](../kernels.py) 对应这两行。

```python
grid = (ceil(n / tile), ceil(m / tile))
threads = (16, 8) if name == "register_tile" else (tile, tile)
```

前馈层取 $T=16$ 时，`grid = (64, 512)`，共 32,768 个块。每块 256 个线程。GPU 根据空闲资源分批调度这些块。每块都要把 $K=256$ 分成 16 段来累加。

```cpp
As[ty][tx] = (row < M && base + tx < K) ? A[row * K + base + tx] : 0.0f;
Bs[ty][tx] = (base + ty < K && col < N) ? B[(base + ty) * N + col] : 0.0f;
__syncthreads();
```

`As` 和 `Bs` 是用 `__shared__` 声明的数组，同一块内的线程都能读取。`tx`、`ty` 是块内坐标。`base` 是当前段的起点，每轮通过 `base += TILE` 移到下一段。每个线程各搬一个 $A$ 和 $B$ 的元素。第一个 `__syncthreads()` 等大家搬完，避免读到尚未写好的值。

```cpp
for (int p = 0; p < TILE; ++p) {
    sum += As[ty][p] * Bs[p][tx];
}
__syncthreads();
```

这一段的全局下标是 $k=\text{base}+p$。第二个 `__syncthreads()` 等大家读完，下一段才能覆盖共享内存。边缘线程读到越界位置时填 0，仍然参与同步，最后只写有效输出。

回到图里的右上角。令 `TILE = 2`，一个块只有 4 个线程。它们各自维护一个 `sum`，同时算出 4 个不同的位置。

| 线程 `(tx, ty)` | 第一段搬入的 $A$ 和 $B$ | 第一段乘加 | 第二段乘加 | 最终写回 |
| --- | --- | --- | --- | --- |
| `(0, 0)` | 1 和 2 | $1\times2+2\times1=4$ | $3\times3+4\times1=13$ | `C[0, 2] = 17` |
| `(1, 0)` | 2 和 1 | $1\times1+2\times0=1$ | $3\times2+4\times1=10$ | `C[0, 3] = 11` |
| `(0, 1)` | 5 和 1 | $5\times2+6\times1=16$ | $7\times3+8\times1=29$ | `C[1, 2] = 45` |
| `(1, 1)` | 6 和 0 | $5\times1+6\times0=5$ | $7\times2+8\times1=22$ | `C[1, 3] = 27` |

看第三行。线程 `(0, 1)` 自己搬了 5 和 1，还要用线程 `(0, 0)` 搬来的 2 和线程 `(1, 1)` 搬来的 6。这就是它在乘加之前要等其他线程的原因。

算一块 $16\times16$ 的输出，在一段长度为 16 的计算里，朴素版按代码要读 $2\times16^3=8192$ 个输入值。协作搬运只需从全局内存取 $2\times16^2=512$ 个值，再从共享内存复用。这个数字统计代码中的读取次数。GPU 缓存也能复用数据，实际显存流量需要另测。[CUDA 共享内存示例](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#shared-memory)

<br>

### 3.3 寄存器版，一个线程算 32 个数

`register_tile` 把输出块扩大到 $64\times64$，每块使用 $16\times8=128$ 个线程。每个线程用寄存器保存 `acc[8][4]`。寄存器用来保存线程反复使用的少量数据。

```cpp
float left[8], right[4];
#pragma unroll
for (int i = 0; i < 8; ++i) left[i] = As[ty + 8 * i][p];
#pragma unroll
for (int j = 0; j < 4; ++j) right[j] = Bs[p][tx + 16 * j];
#pragma unroll
for (int i = 0; i < 8; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] += left[i] * right[j];
}
```

`#pragma unroll` 提示编译器展开循环。这里的 `i`、`j` 是线程私有小矩阵中的下标。固定一个 `p`，先取 8 个左值和 4 个右值，再把它们两两相乘，完成 32 次乘加。`ty + 8 * i` 选出 8 行，`tx + 16 * j` 选出 4 列，线程之间交错写回。$128\times32=4096$，刚好覆盖整个输出块。

这版每轮沿 $K$ 前进 32 个位置。`As[64][33]` 的最后一列只用来错开相邻行的地址，参与点积的仍是前 32 列。

<br>

## 4. Triton 如何计算一整块

[triton_matmul](../kernels.py) 直接描述一个程序要算的输出块。`BM` 和 `BN` 是块的行数和列数，`BK` 是每次沿 $K$ 前进的长度。程序内部的工作由编译器分给多个线程。

```python
rows = tl.program_id(1) * BM + tl.arange(0, BM)
cols = tl.program_id(0) * BN + tl.arange(0, BN)
acc = tl.zeros((BM, BN), dtype=tl.float32)
```

以 `Triton 64/4w` 为例。`BM = BN = 64`，`BK = 32`。`4w` 表示 4 个 warp，每个 warp 是一起执行指令的 32 个线程。一个程序共 128 个线程。前馈层需要 $16\times128=2048$ 个程序。若程序编号为 $(2,1)$，它负责第 64–127 行、第 128–191 列，下标从 0 开始。

```python
for base in range(0, K, BK):
    ks = base + tl.arange(0, BK)
    a_idx = rows[:, None] * K + ks[None, :]
    b_idx = ks[:, None] * N + cols[None, :]
```

`[:, None]` 把向量排成一列，`[None, :]` 排成一行。两者广播相加就得到整块地址。`a_idx` 选出 $64\times32$ 的输入，`b_idx` 选出 $32\times64$ 的权重。

```python
a = tl.load(A + a_idx, (rows[:, None] < M) & (ks[None, :] < K), other=0.0)
b = tl.load(B + b_idx, (ks[:, None] < K) & (cols[None, :] < N), other=0.0)
acc = tl.dot(a, b, acc, input_precision="ieee")
```

`acc` 保存已经加起来的部分结果。`tl.dot` 完成 $\mathrm{acc}\leftarrow \mathrm{acc}+ab$。当 $K=256$ 时，循环 8 次就算完这一块。

```python
c_idx = rows[:, None] * N + cols[None, :]
tl.store(C + c_idx, acc, (rows[:, None] < M) & (cols[None, :] < N))
```

`tl.store` 只写有效位置。以 $M=513,K=257,N=769$ 为例，最后一块只剩 1 行、1 列，最后一段也只剩 1 个有效的 $k$。`other=0.0` 和写回掩码一起处理这些边界。[Triton 矩阵乘法教程](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)

`CUDA reg` 和 `Triton 64/4w` 都用 128 个线程算 $64\times64$ 个输出，每次处理 32 个 $k$。CUDA 里我们给每个线程指定 8 行和 4 列。Triton 里我们写出整块的乘加，编译器选择线程分工和数据布局。两者的分块相同，实际执行的指令仍可能不同。

<br>

## 5. 运行和计时

在仓库根目录运行。实测环境是 Windows、PyTorch 2.11 和 CUDA 12.8。建议在单独的 CUDA 版 PyTorch 环境中安装依赖。[依赖文件](../requirements.txt) 在 Windows 上选用 `triton-windows`，Linux 上选用 `triton`。[CUDA Python](https://nvidia.github.io/cuda-python/cuda-core/1.2.1/10_minutes_to_cuda_core.html) 通过 NVRTC 在运行时编译 `matmul.cu`。

```bash
python -m pip install -r AI-Infra/10.MatMul/requirements.txt
python AI-Infra/10.MatMul/main.py
```

- **相同输入。** [配置](../configs.json)按 $[M,K,N]$ 写尺寸。种子为 42，每组使用相同的连续 FP32 输入和预分配输出。PyTorch 用 [`highest`](https://docs.pytorch.org/docs/2.11/generated/torch.set_float32_matmul_precision.html)，Triton 用 [`input_precision="ieee"`](https://triton-lang.org/main/python-api/generated/triton.language.dot.html)，避免 TF32 改变计算精度。
- **先验算。** [check](../main.py) 把输出填成 NaN，再回放计算图，逐元素对照 FP64 矩阵乘法。绝对容差 $10^{-3}$，相对容差 $10^{-4}$。`relative_l2` 是误差矩阵的平方和开根号，再除以参考矩阵的同一指标。
- **再计时。** 首次编译后预热 5 次。[CUDA Graph](https://docs.pytorch.org/docs/2.11/notes/cuda.html#cuda-graphs) 记录连续 20 次乘法，每次回放用 CUDA 事件计时，除以 20 得到一次的耗时。10 种配置轮换顺序测 20 轮，取中位数。计时不含编译、数据准备、分配和验算。

$$
P=\frac{2MKN}{t\times10^9},\qquad S=\frac{t_{\mathrm{PyTorch}}}{t}.
$$

$t$ 是一次矩阵乘法的中位毫秒数 `median_ms`。按一次乘法加一次加法计两次运算，$P$ 是每秒万亿次浮点运算数 `tflops`。$S$ 是相对 PyTorch 的吞吐倍数 `relative_to_torch`，大于 1 表示更快。

<br>

## 6. RTX 5080 实测

### 6.1 Transformer 前馈层尺寸

矩阵形状为 $8192\times256$ 乘 $256\times1024$。首测和复测分别启动独立进程。`CUDA 16` 表示共享内存版的块边长为 16，`CUDA reg` 表示寄存器版。Triton 的斜线后面是每个程序的 warp 数。

| 实现 | 首测 ms | 复测 ms | 首测 TFLOP/s | 首测相对 PyTorch |
| --- | ---: | ---: | ---: | ---: |
| PyTorch | 0.1829 | 0.1693 | 23.49 | 1.000× |
| CUDA plain | 1.4362 | 1.3996 | 2.99 | 0.127× |
| CUDA 8 | 1.3999 | 1.3496 | 3.07 | 0.131× |
| CUDA 16 | 1.0719 | 0.9558 | 4.01 | 0.171× |
| CUDA 32 | 1.1371 | 1.0065 | 3.78 | 0.161× |
| CUDA reg | 0.3187 | 0.2875 | 13.48 | 0.574× |
| Triton 32/4w | 0.2425 | 0.2347 | 17.71 | 0.754× |
| Triton 64/4w | 0.1574 | 0.1504 | 27.29 | 1.162× |
| Triton 128/4w | 0.1816 | 0.1732 | 23.65 | 1.007× |
| Triton 128/8w | 0.1882 | 0.1715 | 22.83 | 0.972× |

- 朴素 CUDA 换成共享内存 16 分块，首测吞吐量为原来的 1.34 倍。寄存器版达到朴素版的 4.51 倍，同时也改变了输出块大小和线程分工。
- Triton 的 $64\times64$ 块、4 个 warp 在两次测量中都最快。相对 PyTorch 的吞吐量分别提高 16.2% 和 12.6%。这里测的是单个矩阵乘法，整层训练还需计算偏置、激活和梯度。

<br>

### 6.2 把线程数翻倍有用吗

固定 $128\times128$ 输出块，把 `num_warps` 从 4 改到 8。每个程序从 128 个线程增加到 256 个。每线程寄存器数从 255 降至 228，Triton 报告的寄存器溢出指标 `n_spills` 从 6 降至 0。溢出意味着部分临时值需要放到寄存器以外。

首测时间从 0.1816 变成 0.1882 毫秒，复测从 0.1732 变成 0.1715 毫秒。两次的快慢顺序不同。减少溢出有助于分析资源使用，最终还得看实际耗时。

<br>

### 6.3 换一种矩阵尺寸

下面列出五种代表性写法的首测中位耗时，单位为毫秒。最右列固定使用同一组 Triton 参数。

| $M\times K\times N$ | PyTorch | CUDA plain | CUDA 16 | CUDA reg | Triton 64/4w |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8192 × 256 × 1024 | 0.1829 | 1.4362 | 1.0719 | 0.3187 | 0.1574 |
| 512 × 512 × 512 | 0.0206 | 0.0867 | 0.0612 | 0.0433 | 0.0166 |
| 1024 × 1024 × 1024 | 0.0802 | 0.7283 | 0.5321 | 0.2237 | 0.0889 |
| 2048 × 2048 × 2048 | 0.5503 | 5.8943 | 4.2374 | 1.3292 | 0.6219 |
| 513 × 257 × 769 | 0.0206 | 0.0622 | 0.0494 | 0.0319 | 0.0183 |

| 左图是全部配置的吞吐量，右图是前馈层尺寸的耗时。黑线标出第 25 至第 75 百分位 |
| :---: |
| ![RTX 5080 上五组矩阵尺寸和十种实现配置的首测结果](../output/comparison.png) |

两次测试中，PyTorch 在 1,024 和 2,048 阶方阵上最快，Triton 64/4w 在另外三组上最快。两次各 50 组对照都通过了 FP64 验算，最大的 `relative_l2` 约为 $8.11\times10^{-7}$。后台负载和缓存状态会影响时间。换矩阵形状时，先用 `torch.mm` 建立基线，再挑选分块。

[原始记录](../output/results.json)中的 `results` 保存首测，`replication` 保存独立复测。`times_ms` 是每轮折算出的单次耗时。重新运行 `main.py` 会用当次测量更新结果和图片。

想自己试一次，可以把 [configs.json](../configs.json) 里第一组的 `8192` 改为 `4096`，保留 `256` 和 `1024`。先预测 `Triton 64/4w` 需要多少个程序，再运行。输出行数减半后，程序数从 2,048 降到 1,024，每个程序仍沿 $K$ 循环 8 次。观察耗时是否也减半。
