# Activation checkpointing
[中文](README.md) | English

<br>

## 1. Directory

```text
04.Gradient-Checkpointing
├── main.py             # Standard training versus checkpointing each block
└── output              # Experiment results
```

The [training settings](../../configs.json) and [data split](../../training.py) match experiments 02 and 03. The batch stays at 128 sequences. Only recomputation changes.

<br>

## 2. Why does backpropagation need extra memory?

As text passes through a Transformer, each layer computes intermediate values called activations, including attention weights and feed-forward outputs. Backpropagation needs some of them to calculate gradients.

Consider $y=wx$, with input $x$, weight $w$ and final loss $L$. The gradient with respect to $w$ depends on the input seen during the forward pass.

$$
\frac{\partial L}{\partial w}=\frac{\partial L}{\partial y}\,x.
$$

If an earlier operation produced $x$, we can save it directly or keep an earlier input and reconstruct $x$ later. A checkpoint here is a starting point in memory. No model file is written.

<br>

## 3. Recompute one block

Let $h_0$ be the sum of token and position embeddings, $F_i$ the Transformer block at layer $i$, and $h_i$ its output. The variable `hidden` carries the current result.

$$
h_i=F_i(h_{i-1}),\qquad i=1,2,3,4.
$$

[make_step](../main.py#L12) chooses a path for each block. The standard path calls `block(hidden)`. With checkpointing, PyTorch keeps the block input and reruns the required computations during backpropagation.

```python
hidden = model.embed(x)
for block in model.block:
    if recompute:
        hidden = checkpoint(block, hidden, use_reentrant=False)
    else:
        hidden = block(hidden)
```

For an intermediate value inside block 3, recomputation starts from the saved $h_2$. With `use_reentrant=False`, PyTorch can stop once it has the values it needs. [PyTorch checkpoint documentation](https://docs.pytorch.org/docs/2.11/checkpoint.html)

```python
logits = model.lm_head(model.output_norm(hidden))
loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
loss.backward()
optimizer.step()
```

`logits` contains next-token scores and `y` contains the target IDs. The call to `loss.backward()` triggers recomputation. `optimizer.step()` still runs once. Compared with [gradient accumulation](../../03.Gradient-Accumulation/docs/README.en.md), this method processes the full batch of 128 at once.

<br>

## 4. Run

From the repository root, use a CUDA-enabled PyTorch environment.

```bash
python AI-Infra/04.Gradient-Checkpointing/main.py
```

[Setup and metrics](../../README.en.md) · [Raw measurements](../output/results.json)

<br>

## 5. RTX 5080 results

The four-layer Transformer uses FP32 and AdamW at $0.001$. Both modes run six trials with six warm-up and 32 timed updates per trial. Validation loss is measured after update 38.

| Mode | Valid tokens/s | ms/update (range) | Peak allocation | Validation loss |
| --- | ---: | ---: | ---: | ---: |
| Standard | 247,671 | 24.54 (21.92–26.97) | 681.2 MiB | 0.726479 |
| Recompute each block | 212,709 | 28.58 (25.16–34.08) | 281.8 MiB | 0.726479 |

| At a fixed batch of 128, recomputation lowered peak memory and added compute time |
| :---: |
| ![Training throughput, memory and update time with and without checkpointing](../output/comparison.png) |

The maximum absolute gradient difference on the first step was zero. Checkpointing reduced peak allocation by **58.6%** and added about **4.03 ms** per update. It is useful when activations consume too much memory at the desired batch size.
