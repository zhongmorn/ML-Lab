# DDP | Training a Transformer on one and two GPUs
[中文](README.md) | English

<br>

## 1. Directory

```text
01.DDP
├── main.py             # Assign GPUs, repeat runs, compare results
├── benchmark.py        # Split batches, synchronize gradients, time updates
├── configs.json        # Repeats and steps per block
├── plot.py             # Plot loss and throughput
├── check.sbatch        # Run both configurations on the same node
├── requirements.txt    # Reuse the Transformer dependencies
└── output              # Experiment results
```

The benchmark imports the [model](../../../Deep-Learning/04.Transformer/run/model.py), [training settings](../../../Deep-Learning/04.Transformer/run/configs.json) and [synthetic corpus](../../../Deep-Learning/04.Transformer/data/train.txt) from `Deep-Learning/04.Transformer`. Each run starts from the same randomly initialized weights.

<br>

## 2. How both configurations compute one update

### 2.1 Split one batch across two GPUs

Given the Chinese text “猫是”, the target at “猫” is “是”. At each position the model produces 324 vocabulary scores. Cross-entropy measures how much probability the model assigns to the correct next token. A lower loss indicates a higher probability.

[Distributed Data Parallel (DDP)](https://docs.pytorch.org/docs/2.11/generated/torch.nn.parallel.DistributedDataParallel.html) keeps a full copy of the Transformer on each GPU. Two processes each handle one GPU. The global batch stays at 32 sequences per update.

| Mode | GPU 0 | GPU 1 | Sequences per step |
| --- | --- | --- | ---: |
| One GPU | 1–32 | — | 32 |
| Two GPUs with DDP | 1–16 | 17–32 | 32 |

[prepare](../benchmark.py) draws the same batches in both processes. Each row of `indices` represents one update. The process index `rank` selects its share of the batch, and `world_size` is the number of processes.

```python
indices = torch.randint(len(inputs), (DEFAULT_STEPS, BATCH_SIZE))
valid_per_row = (targets != -100).sum(dim=1)
counts = valid_per_row[indices].sum(dim=1)
local_rows = indices.chunk(world_size, dim=1)[rank].contiguous()
```

<br>

### 2.2 Why count tokens when both GPUs receive 16 sequences?

The sequences have different lengths. The original data loader marks padding targets with `-100`, which cross-entropy ignores. The first 16 sequences of the first batch contain 767 valid targets. The other 16 contain 739. Averaging the two local means would give extra weight to tokens in the shorter half.

Let $S_0$ and $S_1$ be the sums of token losses on each GPU and $N$ the number of valid targets in the full batch. The single-GPU mean loss is

$$
N=767+739=1506,\qquad L=\frac{S_0+S_1}{N}.
$$

`counts` stores $N$ for every step. In [update](../benchmark.py), `loss_sum` is the local sum $S_r$ and `global_tokens` is $N$.

```python
logits = model(x)
loss_sum = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="sum")
loss = loss_sum * world_size / global_tokens
loss.backward()
optimizer.step()
```

<br>

### 2.3 Why multiply by two before backpropagation?

DDP averages the gradients from both GPUs during `loss.backward()`. Gradients tell the optimizer how to adjust each weight. Multiplying the local sums by two before dividing by $N$ cancels the factor of one half in that average.

$$
g=\frac{1}{2}\left(\nabla_\theta\frac{2S_0}{N}+\nabla_\theta\frac{2S_1}{N}\right)
=\nabla_\theta L.
$$

Here $\theta$ denotes model parameters, $\nabla_\theta$ takes the gradient with respect to them, and $g$ is the shared gradient. Both processes apply the same AdamW update with `optimizer.step()`. Different summation orders can introduce small floating-point differences.

<br>

## 3. Running the benchmark

### Local GPU

Start at the repository root with a CUDA-enabled PyTorch environment active. The local run used `conda activate RL`.

```bash
cd AI-Infra/01.DDP
python -m pip install -r requirements.txt
python main.py
```

<br>

### One and two GPUs on Slurm

Keep `AI-Infra/01.DDP` and `Deep-Learning/04.Transformer` in their original relative locations. On the Linux cluster, activate a PyTorch environment with CUDA and NCCL, the library used for GPU communication. Adjust the `gpu` partition, account or GPU type in [check.sbatch](../check.sbatch) to match your cluster.

From the repository root, change to the experiment directory. The [preflight check](https://slurm.schedmd.com/sbatch.html) checks the resource request without submitting a job.

```bash
cd AI-Infra/01.DDP
python -m pip install -r requirements.txt
sbatch --test-only check.sbatch
```

Once the allocation and compute budget are confirmed, submit from the same directory.

```bash
sbatch check.sbatch
```

The script requests two GPUs on one node. It runs `python main.py` on the first GPU, then starts two processes with [torchrun](https://docs.pytorch.org/docs/2.11/elastic/run.html).

```bash
python -m torch.distributed.run --standalone --nproc-per-node=2 main.py
```

The script already includes this command. Only rank 0 writes results. Under `output/slurm-<job-id>`, `single.json` and `ddp.json` contain the measurements and `comparison.png` overlays both runs.

<br>

## 4. Results

The 2,048 synthetic texts train a 59,796-parameter Transformer with width 48, one attention head and a maximum length of 64 tokens. AdamW uses a fixed learning rate of $0.003$ and seed 42. Each configuration runs three times for 1,200 updates. The first 100 steps warm up the GPU. The table reports the run with median throughput.

| Environment | Batch per GPU | Valid tokens/s | ms/step | Peak allocation per GPU | Final reference loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Local RTX 5080 | 32 | 290,449 | 5.234 | 38.41 MiB | 0.270516 |
| Cluster, one GPU | 32 | Pending | — | — | — |
| Cluster, two GPUs with DDP | 16 | Pending | — | — | — |

The three [local measurements](../output/single.json) were 290,449, 289,374 and 295,460 valid tokens/s. The first run had the median throughput. It processed 1,672,173 valid tokens in 5.757 seconds over 1,100 timed steps. Loss on the fixed training reference batch fell from 5.916069 to 0.270516.

| Left, training cross-entropy per 100 steps. Right, throughput per block after warm-up. The dashed line shows throughput over the full timed interval. |
| :---: |
| ![Training loss and valid token throughput on one RTX 5080](../output/training.png) |

Data is already on the GPU when timing starts. Timing includes batch selection, forward and backward passes, gradient synchronization and optimizer updates. Each block ends after GPU work completes. For DDP, the slower process determines each block's time. Memory measures peak PyTorch tensor allocation, taking the larger value across GPUs.

Let $R_1$ and $R_2$ denote valid tokens per second on one and two GPUs in the same Slurm job. The report stores speedup $S$ as `speedup` and parallel efficiency $E$ as `efficiency`.

$$
S=\frac{R_2}{R_1},\qquad E=\frac{S}{2}.
$$

$S>1$ means two GPUs trained faster. For this small model, gradient communication may cost more time than splitting the computation saves. The two measurements on the cluster are needed to determine the actual speedup.
