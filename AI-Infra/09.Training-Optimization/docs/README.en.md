# Transformer | Measure optimizations in a full training step
[中文](README.md) | English

<br>

## 1. Directory

```text
09.Training-Optimization
├── main.py             # Combine precision and attention implementations
├── configs.json        # Depth, total steps and repetitions
└── output              # Experiment results
```

<br>

## 2. What changes

The two-layer model in the [architecture comparison](../../07.Transformer-Scaling/docs/README.en.md) ran quickly and finished close to the four-layer baseline in validation loss. Keep those two layers fixed. Each batch still holds 128 windows of 64 positions and the model returns 324 next-token scores per position.

In [main.py](../main.py), `modes` stores two switches. `make_step` unpacks them as `use_bf16, use_sdpa = option`.

| Mode | `use_bf16` | `use_sdpa` | Question |
| --- | --- | --- | --- |
| FP32 | `False` | `False` | How fast is the original implementation? |
| FP32+SDPA | `False` | `True` | What happens if only attention changes? |
| BF16 | `True` | `False` | What happens if only precision changes? |
| BF16+SDPA | `True` | `True` | How do the changes work together? |

<br>

## 3. Implementation

### 3.1 Keep the weights and replace the attention computation

```python
self.qkv = original.qkv
self.projection = original.projection
```

`SDPAAttention` reuses both projections, so the optimizer retains its parameter references. `qkv` maps 256 features per position to three groups of 256. Each group splits into four heads with 64 features each.

```python
q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
context = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
return self.projection(context.transpose(1, 2).reshape(batch, length, width))
```

The query `q`, key `k` and value `v` tensors each have shape $128\times4\times64\times64$. `context` only reads current and earlier positions. Merging heads restores shape $128\times64\times256$. See the [attention equation and worked example](../../08.SDPA/docs/README.en.md) for the middle operation.

<br>

### 3.2 Enable BF16 for eligible operations

```python
with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
    logits = model(x)
    loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
loss.backward()
optimizer.step()
```

`autocast` uses BF16 for eligible operations while parameters stay in FP32. `backward()` and `optimizer.step()` run outside the context. Every mode uses `validation_loss` from [training.py](../../training.py) for FP32 evaluation.

<br>

## 4. Run

From the repository root, use a CUDA-enabled PyTorch environment.

```bash
python AI-Infra/09.Training-Optimization/main.py
```

[Setup and metrics](../../README.en.md) · [Raw measurements](../output/results.json)

The [local configuration](../configs.json) overrides depth and repetitions from the [shared configuration](../../configs.json). Subtract warm-up steps from `total_steps` to obtain `timed_steps`. To test a deeper model, change only the local `layers` from 2 to 4 and repeat all four modes.

<br>

## 5. First run on the RTX 5080

The model has two layers, width 256, four heads and 1,746,244 parameters. Seed 42 fixes initialization and batches. The training split contains 1,920 texts and validation has 128. AdamW uses a learning rate of $0.001$. Each trial runs 160 updates, with six warm-ups and 935,045 valid tokens in 154 timed steps. Starting order rotates across eight trials.

| Mode | Valid tokens/s | ms/update (range) | Peak MiB | Validation loss |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 709,154 | 8.56 (5.72–12.55) | 397.1 | 0.289549 |
| FP32+SDPA | 744,228 | 8.16 (5.06–12.49) | 381.4 | 0.289549 |
| BF16 | 740,339 | 8.20 (6.75–8.81) | 296.0 | 0.289462 |
| BF16+SDPA | 932,261 | 6.51 (5.33–7.06) | 271.3 | 0.289301 |

| Training throughput, peak memory and update time from left to right |
| :---: |
| ![Four precision and attention combinations in a two-layer Transformer](../output/comparison.png) |

Times are medians and memory is the largest peak. Validation loss comes from the first trial of each mode. The eight timing trials reuse the same initialization and batches.

$$
g_R=\frac{R_1}{R_0}-1,\qquad
s_M=1-\frac{M_1}{M_0}.
$$

The throughput gain $g_R$ and memory saving $s_M$ use two measurements. $R$ is `tokens_per_s` and $M$ is `peak_mib`. Subscript 0 denotes FP32 and 1 denotes BF16+SDPA. Throughput increased **31.5%**, peak memory fell **31.7%** and time per update fell **23.9%**. The four validation losses differed by less than 0.0003.

To isolate the effect of SDPA, hold precision fixed. Adding SDPA to BF16 increased full training throughput by **25.9%**. The feed-forward network, gradients and optimizer still take time. The [isolated attention benchmark](../../08.SDPA/docs/README.en.md) also uses smaller batches, so its speedup cannot predict full-step speedup directly.

<br>

## 6. Repeat the comparison

A fresh process ran the same code and settings on the same RTX 5080. Each run reports median throughput from eight trials. The [results file](../output/results.json) stores the second run under `replication`.

| Mode | First run, valid tokens/s | Second run, valid tokens/s | Peak in both runs, MiB |
| --- | ---: | ---: | ---: |
| FP32 | 709,154 | 815,746 | 397.1 |
| FP32+SDPA | 744,228 | 924,399 | 381.4 |
| BF16 | 740,339 | 676,146 | 296.0 |
| BF16+SDPA | 932,261 | 839,833 | 271.3 |

- **Keep precision fixed.** SDPA raised FP32 throughput by 4.9% and 13.3%. In BF16 the increases were 25.9% and 24.2%. BF16+SDPA beat plain BF16 in all 16 paired trials.
- **Change both settings.** The gain of BF16+SDPA over FP32 went from 31.5% to 3.0%. FP32+SDPA led the second run. Other work on the GPU and short measurement windows can affect rankings.
- **Check memory and loss.** Each mode reproduced its peak allocation and final loss. For a tighter memory budget, start with BF16+SDPA. For speed, include FP32+SDPA in the comparison.
