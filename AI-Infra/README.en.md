# AI Infra | Single-GPU training and inference
[中文](README.md) | English

AI infrastructure determines how efficiently a model uses computing resources. These experiments measure memory, training speed and generation latency, then check whether an optimization changes the result.

<br>

## 1. What can one RTX 5080 run?

The single-GPU paths of all ten experiments ran on one 16 GB RTX 5080. Experiment 01 includes a cluster script. The two-GPU comparison is pending.

1. **Follow the learning process.** Start with [07 and its learning curves](07.Transformer-Scaling/docs/README.en.md). Track how the probability of the next character changes, then compare two and four layers after 32 and 160 updates.
2. **Find the expensive operations.** Use [06 and its operator list](06.Profiler/docs/README.en.md) to locate the feed-forward layer that receives an $8192\times256$ matrix.
3. **Change one setting.** Try 02 for reduced precision and 08 for attention on long sequences. If a batch exceeds available memory, compare 03 and 04.
4. **Measure the complete update.** The [four modes in 09](09.Training-Optimization/docs/README.en.md) toggle BF16 and SDPA on the same two-layer model. Check validation loss alongside throughput.
5. **Write a GPU kernel.** Take the feed-forward shape from 06 into [10.MatMul](10.MatMul/docs/README.en.md). Compute one entry by hand, then trace how CUDA and Triton divide a tile among threads.

For generation latency, start with 05. It loads trained weights and measures the wait for new tokens.

| Experiment | Question | Local observation |
| --- | --- | --- |
| [01.DDP](01.DDP/docs/README.en.md) | Can two GPUs update the same model together? | Single-GPU baseline measured, cluster comparison pending |
| [02.Mixed-Precision](02.Mixed-Precision/docs/README.en.md) | Which operations can use fewer bits? | BF16 reduced peak allocation by 30.2% |
| [03.Gradient-Accumulation](03.Gradient-Accumulation/docs/README.en.md) | What if 128 sequences do not fit at once? | Eight passes cut the peak from 672.2 to 150.9 MiB |
| [04.Gradient-Checkpointing](04.Gradient-Checkpointing/docs/README.en.md) | What if intermediate tensors take too much memory? | Recomputing cut the peak by 58.6% and added 16.4% per update |
| [05.KV-Cache](05.KV-Cache/docs/README.en.md) | Can the next token reuse work from earlier tokens? | Generating 32 tokens for one request fell from 30.35 to 23.42 ms |
| [06.Profiler](06.Profiler/docs/README.en.md) | Which stage takes the most time? | Backward accounted for 64.0% |
| [07.Transformer-Scaling](07.Transformer-Scaling/docs/README.en.md) | How do depth, width and head count affect learning? | Two layers reached 1.79 times the throughput of four with similar final loss |
| [08.SDPA](08.SDPA/docs/README.en.md) | Why is long-context attention expensive? | At length 1,024, additional peak memory fell from 265.00 to 28.26 MiB |
| [09.Training-Optimization](09.Training-Optimization/docs/README.en.md) | How do both optimizations affect full training? | BF16+SDPA cut peak memory by 31.7% in both runs. The fastest mode changed |
| [10.MatMul](10.MatMul/docs/README.en.md) | How do threads share data during a matrix product? | Triton 64/4w led on the feed-forward shape. PyTorch led on the two largest squares |

<br>

## 2. Run the experiments

Start at the repository root in an environment with CUDA-enabled PyTorch, for example `conda activate RL`. Each command runs independently. For 01–09, keep `Deep-Learning/04.Transformer` in its original location for the model, corpus and trained weights.

```bash
python -m pip install -r AI-Infra/requirements.txt
python AI-Infra/01.DDP/main.py
python AI-Infra/02.Mixed-Precision/main.py
python AI-Infra/03.Gradient-Accumulation/main.py
python AI-Infra/04.Gradient-Checkpointing/main.py
python AI-Infra/05.KV-Cache/main.py
python AI-Infra/06.Profiler/main.py
python AI-Infra/07.Transformer-Scaling/main.py
python AI-Infra/08.SDPA/main.py
python AI-Infra/09.Training-Optimization/main.py
```

Experiment 10 generates its own inputs. Use a separate CUDA-enabled PyTorch environment with the CUDA Python and Triton dependencies below.

```bash
python -m pip install -r AI-Infra/10.MatMul/requirements.txt
python AI-Infra/10.MatMul/main.py
```

On this computer, `conda run -n RL python AI-Infra/09.Training-Optimization/main.py` selects the CUDA environment. Each run updates the data and plot in its own `output` directory. Experiments 02–10 write `results.json` and `comparison.png`. The local files for 01 are `single.json` and `training.png`.

<br>

## 3. Read the measurements

- **Token throughput** counts valid tokens processed per second. Here one Chinese character usually corresponds to a token. Training throughput excludes padding.
- **Matrix throughput** in 10 counts trillions of floating-point operations per second (TFLOP/s). Compare the same shape and precision.
- **Time per update** includes all forward and backward passes needed for one optimizer step, even if gradients accumulate across several passes.
- **Peak allocation** measures the maximum memory PyTorch allocates to tensors during timing. Driver memory, other processes and unused reserved space are separate. $1\,\mathrm{MiB}=2^{20}$ bytes.
- **Validation loss** measures next-token prediction error on held-out text. If a faster run has much higher loss, check precision, gradients and sampling.

[bench.py](bench.py) synchronizes the GPU before and after timing. In 02–05 and 09, `times_s` records each trial. Let $N$ be the number of valid tokens, $t$ the median duration in seconds and $U$ the number of timed updates.

$$
\text{tokens/s}=\frac{N}{t},\qquad \text{ms/step}=\frac{1000t}{U}.
$$

The GPU was already handling other work when the measurements began. Compare speeds within each experiment. In the short four-layer run in 02, BF16 reduced memory with slightly lower throughput. The longer two-layer run in 09 benefited from BF16 with SDPA. Multiplying the speedups from different setups would be misleading.

<br>

## 4. Keep the comparisons fair

[training.py](training.py) handles the common steps in 02–04. The [configuration](configs.json) stacks four of the original [Transformer blocks](../Deep-Learning/04.Transformer/run/model.py) with width 256 and four attention heads. The resulting 3,325,764 parameters make memory differences easier to see. Experiments 01 and 05 use the smaller single-layer model.

1. Hold out 128 of the 2,048 [synthetic texts](../Deep-Learning/04.Transformer/data/train.txt) for validation. Use the other 1,920 to build the vocabulary and train on windows of up to 64 tokens.
2. Start every run from the same weights, with seed 42 and AdamW at a fixed learning rate of $0.001$. Each update uses the same 128 sequences across conditions.
3. Warm up for six optimizer steps and time the next 32, covering 194,502 valid tokens. Rotate run order across six trials per condition. Report median time and the largest peak allocation.
4. On the first trial, record the maximum absolute first-step gradient difference `max_grad_error` from the baseline and evaluate in FP32 after 38 updates. Check the actual AdamW update count on every run. Data preparation, validation and plotting are outside the timed interval.

Experiment 05 loads the [existing weights](../Deep-Learning/04.Transformer/output/weights.pt) and checks generated token IDs at every step.

06 times stages with CUDA events. 07 and 09 train for 160 updates. 07 changes the architecture and initialization, while 09 holds the architecture and seed fixed. 08 isolates attention using random tensors. The memory column in 08 subtracts the allocated inputs and upstream gradient.

<br>

## 5. Repeat on the same GPU

Fresh processes ran experiments 06–10 with the same settings. The plots show the first run. The `replication` field in each `output/results.json` holds the second run.

| Metric | First run | Second run |
| --- | ---: | ---: |
| 06 Backward share of update time | 64.0% | 65.9% |
| 07 Two-layer throughput relative to four layers | 1.79× | 1.81× |
| 08 Isolated SDPA speedup at length 1,024 | 5.06× | 4.41× |
| 09 Throughput gain from adding SDPA to BF16 | 25.9% | 24.2% |
| 09 Throughput gain from FP32 to BF16+SDPA | 31.5% | 3.0% |
| 10 Feed-forward matrix throughput gain from PyTorch to Triton 64/4w | 16.2% | 12.6% |

Experiment 07 used seven architectures, three initialization seeds and eight validation checkpoints. All 168 losses matched the first run. In 09, BF16+SDPA cut peak memory by 31.7% both times, but the fastest mode changed. Hold the other settings fixed and repeat the measurement to isolate an optimization.
