# MatMul | Matrix multiplication in CUDA and Triton
[中文](README.md) | English

[Illustrated guide (PDF in Chinese, 12 pages)](MatMul-Guide.pdf) · From one dot product to parallel GPU tiles.

<br>

## 1. Directory

```text
10.MatMul
├── main.py             # Generate inputs, check outputs and measure time
├── configs.json        # Matrix shapes, tile sizes and timing rounds
├── matmul.cu           # Naive, shared-memory and register-tiled CUDA kernels
├── kernels.py          # Compile and launch CUDA kernels and define the Triton kernel
├── plot.py             # Plot throughput and latency
├── requirements.txt    # Experiment dependencies
└── output              # Experiment results
```

<br>

## 2. Compute one output by hand

The feed-forward layer in [06.Profiler](../../06.Profiler/docs/README.en.md) expands each position from 256 to 1,024 features. Flattening 128 sequences of 64 positions gives $128\times64=8192$ rows. We use random values of the same shape to isolate matrix multiplication. Bias, activation and backward passes are outside the measurement.

| Matrix | Shape | Role in the feed-forward layer |
| --- | --- | --- |
| $A$, called `a` | $M\times K=8192\times256$ | Each row holds the input features for one position |
| $B$, called `b` | $K\times N=256\times1024$ | Each column holds the weights for one output feature |
| $C$, called `c` | $M\times N=8192\times1024$ | Each row holds the transformed features |

In [main.py](../main.py), PyTorch computes $C=AB$ with `torch.mm(a, b, out=c)`. Both inputs share dimension $K$. To get row $i$, column $j$ of the output, pair row $i$ of $A$ with column $j$ of $B$. Multiply each pair at position $k$ and add the products.

$$
C_{ij}=\sum_{k=0}^{K-1} A_{ik}B_{kj}.
$$

Take two $4\times4$ matrices and split them into $2\times2$ tiles. With zero-based indices, `C[1, 2]` is in the second row and third column.

| Green covers the first two terms, orange the last two. Blue marks the output tile |
| :---: |
| ![The highlighted entries pair 5, 6, 7, 8 with 2, 1, 3, 1 for a dot product of 45](tiling.png) |

$$
C_{1,2}=\underbrace{5\times2+6\times1}_{16}
       +\underbrace{7\times3+8\times1}_{29}=45.
$$

The same inputs give the other three entries of the upper-right tile. Multiply the green tiles, multiply the orange tiles, then add the partial results entry by entry.

$$
\begin{bmatrix}4&1\\16&5\end{bmatrix}
+
\begin{bmatrix}13&10\\29&22\end{bmatrix}
=
\begin{bmatrix}17&11\\45&27\end{bmatrix}.
$$

**Parallelism** assigns different outputs to threads that can run at the same time. **Tiling** lets threads reuse inputs. Outputs along one row share a row of $A$. Outputs along one column share a column of $B$. Each tile writes to its own region and accumulates successive pieces along $K$.

<br>

## 3. How CUDA assigns work

A CUDA kernel is a function that many GPU threads execute. [matmul.cu](../matmul.cu) contains three versions. In [cuda_runner](../kernels.py), `grid` specifies the number of thread blocks and `block` sets the thread layout inside each one.

### 3.1 One thread per output

```cpp
int row = blockIdx.y * blockDim.y + threadIdx.y;
int col = blockIdx.x * blockDim.x + threadIdx.x;
if (row >= M || col >= N) return;
```

`blockIdx` identifies the block, `blockDim` gives its dimensions and `threadIdx` identifies a thread inside it. The `x` axis selects columns and `y` selects rows. With the $2\times2$ tiles in the figure, the upper-right block has index $(1,0)$. Thread $(0,1)$ in that block owns `row = 1`, `col = 2`.

```cpp
float sum = 0.0f;
for (int p = 0; p < K; ++p) {
    sum += A[row * K + p] * B[p * N + col];
}
C[row * N + col] = sum;
```

The matrices are contiguous in row-major order. Skipping `row` rows of $A$ skips `row * K` elements, so `A[row * K + p]` selects $A_{i,k}$, with `p` playing the role of $k$. Neighboring threads along the same row repeatedly request the same `A[row * K + p]`.

<br>

### 3.2 Load tiles together in shared memory

Let $T$ denote `TILE`, the output tile width and height. `cuda_module` supplies it at compile time. Each block has $T^2$ threads. Round up along columns and rows to cover the output.

$$
G_x=\left\lceil\frac{N}{T}\right\rceil,\qquad
G_y=\left\lceil\frac{M}{T}\right\rceil.
$$

These lines in [cuda_runner](../kernels.py) set up the launch.

```python
grid = (ceil(n / tile), ceil(m / tile))
threads = (16, 8) if name == "register_tile" else (tile, tile)
```

For the feed-forward shape and $T=16$, `grid = (64, 512)` gives 32,768 blocks of 256 threads. The GPU schedules blocks as resources become available. Each block accumulates 16 slices along $K=256$.

```cpp
As[ty][tx] = (row < M && base + tx < K) ? A[row * K + base + tx] : 0.0f;
Bs[ty][tx] = (base + ty < K && col < N) ? B[(base + ty) * N + col] : 0.0f;
__syncthreads();
```

The `__shared__` arrays `As` and `Bs` are visible to every thread in the block. `tx` and `ty` are local coordinates. `base` starts the current slice and `base += TILE` advances to the next one. Each thread loads one element of $A$ and one of $B$. The first `__syncthreads()` makes all threads wait until the entire slice is available.

```cpp
for (int p = 0; p < TILE; ++p) {
    sum += As[ty][p] * Bs[p][tx];
}
__syncthreads();
```

The global index is $k=\text{base}+p$. The second `__syncthreads()` prevents the next slice from overwriting values that other threads still need. Threads at the edge load zero for out-of-range positions and still join both barriers. Only valid outputs are written.

Return to the upper-right tile in the figure. With `TILE = 2`, four threads keep separate `sum` values and compute four different outputs in parallel.

| Thread `(tx, ty)` | $A$ and $B$ loaded in slice 1 | Slice 1 | Slice 2 | Final store |
| --- | --- | --- | --- | --- |
| `(0, 0)` | 1 and 2 | $1\times2+2\times1=4$ | $3\times3+4\times1=13$ | `C[0, 2] = 17` |
| `(1, 0)` | 2 and 1 | $1\times1+2\times0=1$ | $3\times2+4\times1=10$ | `C[0, 3] = 11` |
| `(0, 1)` | 5 and 1 | $5\times2+6\times1=16$ | $7\times3+8\times1=29$ | `C[1, 2] = 45` |
| `(1, 1)` | 6 and 0 | $5\times1+6\times0=5$ | $7\times2+8\times1=22$ | `C[1, 3] = 27` |

Look at the third row. Thread `(0, 1)` loads 5 and 1. It also needs the 2 loaded by thread `(0, 0)` and the 6 loaded by thread `(1, 1)`. This is why it waits for its neighbors before multiplying.

For a $16\times16$ output tile and one slice of length 16, the naive code requests $2\times16^3=8192$ input elements. The cooperative load fetches $2\times16^2=512$ elements from global memory, then reuses them in shared memory. These counts describe the code. Hardware caches can also reuse data, so actual memory traffic requires a separate measurement. [CUDA shared memory example](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#shared-memory)

<br>

### 3.3 Accumulate 32 outputs per thread in registers

`register_tile` assigns $16\times8=128$ threads to a $64\times64$ output tile. Each thread keeps its own `acc[8][4]` in registers, small storage for values the thread uses repeatedly.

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

`#pragma unroll` asks the compiler to expand a loop. Here `i` and `j` index the thread's private array. At a fixed `p`, the thread reads eight left values and four right values. Pairing them gives 32 multiply-adds. `ty + 8 * i` picks eight rows and `tx + 16 * j` picks four columns. The threads cover $128\times32=4096$ distinct outputs.

Each slice advances 32 positions along $K$. The extra column in `As[64][33]` shifts the starting addresses of adjacent rows. Only the first 32 columns enter the dot products.

<br>

## 4. How Triton computes a tile

[triton_matmul](../kernels.py) describes the output tile owned by one program. `BM` and `BN` count its rows and columns. `BK` is the slice length along $K$. The compiler distributes work inside the program among threads.

```python
rows = tl.program_id(1) * BM + tl.arange(0, BM)
cols = tl.program_id(0) * BN + tl.arange(0, BN)
acc = tl.zeros((BM, BN), dtype=tl.float32)
```

For `Triton 64/4w`, `BM = BN = 64` and `BK = 32`. The suffix `4w` means four warps. A warp is a group of 32 threads that execute instructions together. Each program uses 128 threads, and the feed-forward shape needs $16\times128=2048$ programs. Program $(2,1)$ computes rows 64–127 and columns 128–191, counting from zero.

```python
for base in range(0, K, BK):
    ks = base + tl.arange(0, BK)
    a_idx = rows[:, None] * K + ks[None, :]
    b_idx = ks[:, None] * N + cols[None, :]
```

`[:, None]` makes a column and `[None, :]` makes a row. Adding them broadcasts the offsets across the tile. `a_idx` selects a $64\times32$ input tile and `b_idx` selects a $32\times64$ weight tile.

```python
a = tl.load(A + a_idx, (rows[:, None] < M) & (ks[None, :] < K), other=0.0)
b = tl.load(B + b_idx, (ks[:, None] < K) & (cols[None, :] < N), other=0.0)
acc = tl.dot(a, b, acc, input_precision="ieee")
```

`acc` holds the partial sum. `tl.dot` performs $\mathrm{acc}\leftarrow \mathrm{acc}+ab$. For $K=256$, eight iterations finish the tile.

```python
c_idx = rows[:, None] * N + cols[None, :]
tl.store(C + c_idx, acc, (rows[:, None] < M) & (cols[None, :] < N))
```

`tl.store` writes only valid positions. With $M=513,K=257,N=769$, the bottom-right tile has one valid row and one valid column. Its last slice has just one valid $k$. `other=0.0` pads the loads and the store mask protects the output. [Triton matrix multiplication tutorial](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)

`CUDA reg` and `Triton 64/4w` both use 128 threads for a $64\times64$ tile and advance by 32 along $K$. The CUDA code explicitly assigns eight rows and four columns to each thread. In Triton we write a tile operation and the compiler chooses the thread mapping and data layout. Matching tile sizes can still produce different instructions.

<br>

## 5. Run and measure

Run from the repository root. The measurements used Windows, PyTorch 2.11 and CUDA 12.8. Use a separate environment with CUDA-enabled PyTorch. The [requirements](../requirements.txt) select `triton-windows` on Windows and `triton` on Linux. [CUDA Python](https://nvidia.github.io/cuda-python/cuda-core/1.2.1/10_minutes_to_cuda_core.html) compiles `matmul.cu` at runtime through NVRTC.

```bash
python -m pip install -r AI-Infra/10.MatMul/requirements.txt
python AI-Infra/10.MatMul/main.py
```

- **Use the same inputs.** The [configuration](../configs.json) lists dimensions as $[M,K,N]$. With seed 42, each implementation uses the same contiguous FP32 matrices and preallocated output for a given shape. PyTorch uses [`highest`](https://docs.pytorch.org/docs/2.11/generated/torch.set_float32_matmul_precision.html) and Triton uses [`input_precision="ieee"`](https://triton-lang.org/main/python-api/generated/triton.language.dot.html) to avoid TF32 rounding.
- **Check the result first.** [check](../main.py) fills the output with NaNs, replays the graph and compares each element with an FP64 matrix product. Absolute tolerance is $10^{-3}$ and relative tolerance is $10^{-4}$. `relative_l2` divides the square root of the sum of squared errors by the same norm of the reference.
- **Time the GPU work.** After compilation, warm up five times. A [CUDA Graph](https://docs.pytorch.org/docs/2.11/notes/cuda.html#cuda-graphs) captures 20 multiplications. CUDA events time one replay. Divide by 20 for the time per multiplication. Rotate the order of the ten configurations over 20 rounds and take the median. The measurement excludes compilation, input preparation, allocation and validation.

$$
P=\frac{2MKN}{t\times10^9},\qquad S=\frac{t_{\mathrm{PyTorch}}}{t}.
$$

$t$ is the median time per multiplication in milliseconds, `median_ms`. Counting each multiply-add as two operations gives $P$ in trillions of floating-point operations per second, `tflops`. $S$ is throughput relative to PyTorch, `relative_to_torch`. Values above 1 indicate higher throughput.

<br>

## 6. RTX 5080 results

### 6.1 Transformer feed-forward shape

The product is $8192\times256$ by $256\times1024$. The two runs used separate processes. `CUDA 16` denotes a shared-memory tile of width 16 and `CUDA reg` denotes register tiling. The number after the slash in each Triton label counts warps per program.

| Implementation | First ms | Repeat ms | First TFLOP/s | First vs. PyTorch |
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

- In the first run, the shared-memory kernel with width 16 delivered 1.34 times the throughput of naive CUDA. Register tiling reached 4.51 times the naive throughput. That version also changed tile size and thread assignments.
- Triton with a $64\times64$ tile and four warps led both runs. Throughput exceeded PyTorch by 16.2% and 12.6%. These figures cover a single matrix product. Training an entire layer also involves bias, activations and gradients.

<br>

### 6.2 Does doubling the thread count help?

Keep the output tile at $128\times128$ and raise `num_warps` from 4 to 8. The program grows from 128 to 256 threads. Registers per thread fall from 255 to 228, and Triton's `n_spills` drops from 6 to 0. Spilling means some temporary values need storage outside registers.

The first run went from 0.1816 to 0.1882 ms. The repeat went from 0.1732 to 0.1715 ms. The ranking reversed. Spill counts help explain resource use, but elapsed time determines which setting wins.

<br>

### 6.3 Change the matrix shape

The table shows first-run median times in milliseconds for five representative configurations. The last column uses one fixed Triton configuration across all shapes.

| $M\times K\times N$ | PyTorch | CUDA plain | CUDA 16 | CUDA reg | Triton 64/4w |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8192 × 256 × 1024 | 0.1829 | 1.4362 | 1.0719 | 0.3187 | 0.1574 |
| 512 × 512 × 512 | 0.0206 | 0.0867 | 0.0612 | 0.0433 | 0.0166 |
| 1024 × 1024 × 1024 | 0.0802 | 0.7283 | 0.5321 | 0.2237 | 0.0889 |
| 2048 × 2048 × 2048 | 0.5503 | 5.8943 | 4.2374 | 1.3292 | 0.6219 |
| 513 × 257 × 769 | 0.0206 | 0.0622 | 0.0494 | 0.0319 | 0.0183 |

| Left, throughput for every configuration. Right, feed-forward latency with black bars spanning the 25th to 75th percentiles |
| :---: |
| ![First-run results for five shapes and ten configurations on the RTX 5080](../output/comparison.png) |

In both runs PyTorch led on the 1,024 and 2,048 square matrices. Triton 64/4w led on the other three shapes. All 50 comparisons in each run passed the FP64 check. The largest `relative_l2` was about $8.11\times10^{-7}$. Background load and cache state can change timings. For a new shape, measure `torch.mm` first, then choose a tile.

The [raw data](../output/results.json) store the first run in `results` and the independent repeat in `replication`. Each `times_ms` entry is the per-call time for one round. Running `main.py` again replaces the report and plot with that run's measurements.

For a small exercise, change `8192` to `4096` in the first shape in [configs.json](../configs.json), keeping `256` and `1024`. Predict the grid size for `Triton 64/4w` before running it. Halving the output rows cuts the program count from 2,048 to 1,024. Each program still takes eight slices along $K$. Does the time also halve?
