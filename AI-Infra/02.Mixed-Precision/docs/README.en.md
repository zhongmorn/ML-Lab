# Mixed precision training
[中文](README.md) | English

<br>

## 1. Directory

```text
02.Mixed-Precision
├── main.py             # Automatic mixed precision and loss scaling
└── output              # Experiment results
```

Experiments 02–04 share the [settings](../../configs.json) and [training loop](../../training.py). Here only the computation format changes.

<br>

## 2. Which numbers can use less memory?

The input contains 128 text windows. At each position the model predicts the next token. `logits` holds 324 candidate scores per position and `y` contains target IDs. All three modes use the same samples and AdamW updates.

| Format | Bytes per value | Property |
| --- | ---: | --- |
| FP32 | 4 | Reference precision |
| FP16 | 2 | Narrower range, so very small gradients may round to zero |
| BF16 | 2 | As many exponent bits as FP32, with fewer significant digits |

Take a hidden tensor of shape $128\times64\times256$. These dimensions are batch size, sequence length and features per token. If each number takes $b$ bytes, the tensor occupies

$$
M=\frac{128\times64\times256\times b}{2^{20}}\ \mathrm{MiB}.
$$

That is 8 MiB in FP32 and 4 MiB in a 16-bit format. Weights, optimizer state and some intermediate operations retain FP32 precision, so total memory savings are smaller.

<br>

## 3. How the code changes precision

### Step 1. Choose a format per operation

In [make_step](../main.py#L12), `dtype` selects the format. `autocast` runs eligible matrix multiplications in FP16 or BF16 and keeps cross-entropy in FP32 here. Flattening combines batch and position dimensions so each row of scores corresponds to a target.

```python
with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
    logits = model(x)
    loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
```

<br>

### Step 2. Keep small FP16 gradients from rounding to zero

Loss $L$ measures prediction error. The gradient $\nabla_\theta L$ tells the optimizer how to change parameters $\theta$. Multiply the loss by a scale $S$ before backpropagation, then divide the resulting gradient by $S$.

$$
L'=SL,\qquad g'=\nabla_\theta L'=S\nabla_\theta L,\qquad g=\frac{g'}{S}.
$$

Scaling a gradient of $10^{-8}$ by 1,024 gives about $1.024\times10^{-5}$, which is easier to represent in FP16. The FP16 run enables `scaler` with an initial scale of 1,024.

```python
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

The first line scales the loss and backpropagates. The second unscales and checks the gradients, skipping the update for infinities or NaNs. The third adjusts the scale. The benchmark checks that all 38 updates actually ran. [PyTorch mixed precision](https://docs.pytorch.org/docs/2.11/amp.html)

<br>

## 4. Run

From the repository root, use a CUDA-enabled PyTorch environment.

```bash
python AI-Infra/02.Mixed-Precision/main.py
```

[Setup and metrics](../../README.en.md) · [Raw measurements](../output/results.json)

<br>

## 5. RTX 5080 results

The four-layer Transformer has width 256 and four heads. AdamW uses a learning rate of $0.001$. Each of six trials includes six warm-up and 32 timed updates. Step time shows the median and full range. Validation loss is evaluated in FP32 after step 38.

| Precision | Valid tokens/s | ms/update (range) | Peak allocation | Validation loss |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 264,019 | 23.02 (20.46–24.79) | 672.2 MiB | 0.726479 |
| FP16 | 217,377 | 27.96 (26.44–29.92) | 469.2 MiB | 0.726485 |
| BF16 | 257,175 | 23.63 (21.81–25.65) | 469.2 MiB | 0.726282 |

| Throughput, peak tensor allocation and time per update |
| :---: |
| ![Single-GPU training with FP32, FP16 and BF16](../output/comparison.png) |

BF16 reduced peak allocation by 30.2%. Its median throughput was 2.6% lower than FP32 in this run. The time ranges overlap. All three validation losses were close after 38 updates.
