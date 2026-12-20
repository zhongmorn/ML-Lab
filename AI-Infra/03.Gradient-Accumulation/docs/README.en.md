# Gradient accumulation
[中文](README.md) | English

<br>

## 1. Directory

```text
03.Gradient-Accumulation
├── main.py             # Split batches, accumulate gradients and update weights
└── output              # Experiment results
```

In the [settings](../../configs.json), `batch_size` is the number of sequences per optimizer update. `micro_batches` lists the smaller batch sizes to try.

<br>

## 2. Four backward passes, one update

Suppose you want to update the model using 128 sequences but only 32 fit in memory. Process 32, backpropagate, keep the gradients and release intermediate tensors. The optimizer changes the weights after all four passes.

```text
Batch 1 of 32 → backward → keep gradients
Batch 2 of 32 → backward → add gradients
Batch 3 of 32 → backward → add gradients
Batch 4 of 32 → backward → add gradients → one AdamW update
```

Let $b$ be the micro-batch size, $K$ the number of passes and $B$ the effective batch size. For equal-sized pieces, $B=bK$. Here $32\times4=16\times8=128$.

<br>

## 3. Why not divide each mean loss by four?

The [first update](../../training.py) splits 128 sequences into groups of 32. Their lengths vary, and padding targets carry the label `-100`. The four groups contain 1,467, 1,456, 1,490 and 1,477 valid prediction targets, for a total of 5,890.

Let $S_i$ be the sum of valid token losses in group $i$, $N$ the valid count in the full batch, $L$ the mean loss and $\theta$ the model parameters. Differentiation distributes over the sum.

$$
L=\frac{S_1+S_2+S_3+S_4}{5890},\qquad
\nabla_\theta L=\sum_{i=1}^{K}\nabla_\theta\left(\frac{S_i}{N}\right).
$$

Averaging four local means would overweight tokens in shorter groups. [make_step](../main.py#L11) computes `valid_tokens` once for the full batch and uses it as the common denominator.

```python
optimizer.zero_grad(set_to_none=True)
valid_tokens = (y != -100).sum()
for part_x, part_y in zip(x.split(micro_batch), y.split(micro_batch)):
    logits = model(part_x)
    loss_sum = F.cross_entropy(logits.flatten(0, 1), part_y.flatten(), reduction="sum")
    (loss_sum / valid_tokens).backward()
```

`part_x` and `part_y` are one group of inputs and next-token targets. `reduction="sum"` yields $S_i$. Each `backward()` adds to the parameters' `.grad` tensors. The call to `optimizer.step()` runs once, outside the loop. Clearing the gradients inside the loop would discard earlier contributions. [PyTorch gradient accumulation](https://docs.pytorch.org/docs/2.11/notes/amp_examples.html#gradient-accumulation)

<br>

## 4. Run

From the repository root, use a CUDA-enabled PyTorch environment.

```bash
python AI-Infra/03.Gradient-Accumulation/main.py
```

[Setup and metrics](../../README.en.md) · [Raw measurements](../output/results.json)

<br>

## 5. RTX 5080 results

The four-layer Transformer uses FP32 and AdamW at $0.001$. Each of six trials completes six warm-up and 32 timed updates. Step time covers every micro-batch in an update.

| Micro-batch | Passes | Valid tokens/s | ms/update (range) | Peak allocation | Validation loss |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 1 | 228,854 | 26.56 (23.85–27.28) | 672.2 MiB | 0.726479 |
| 32 | 4 | 82,484 | 73.69 (71.08–99.43) | 226.6 MiB | 0.726479 |
| 16 | 8 | 32,687 | 185.95 (174.03–247.41) | 150.9 MiB | 0.726479 |

| The horizontal axis shows sequences per pass. Each update still uses 128 sequences. |
| :---: |
| ![Throughput, peak memory and update time for three micro-batch sizes](../output/comparison.png) |

With 16 sequences per pass, the maximum absolute first-step gradient difference from the full batch was about $1.86\times10^{-8}$. Peak memory fell 77.6% and each update took about 7.0 times as long. Here all 128 sequences fit comfortably and the full batch ran fastest.
