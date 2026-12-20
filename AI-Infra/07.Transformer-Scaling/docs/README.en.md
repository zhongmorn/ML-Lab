# Transformer | Depth, width and attention heads
[中文](README.md) | English

<br>

## 1. Directory

```text
07.Transformer-Scaling
├── main.py             # Train variants and record validation loss
├── configs.json        # Candidates, initialization seeds and checkpoints
├── plot.py             # Learning curves and performance comparison
└── output              # Experiment results
```

<br>

## 2. Learn to predict the next token

The first held-out example from the [corpus](../../../Deep-Learning/04.Transformer/data/train.txt) starts with “马是什么？” (What is a horse?). The [batch builder](../../../Deep-Learning/04.Transformer/tools/batch.py) shifts the targets by one token. At “是” the model sees “马是” and the next character in this example is “什”.

| Position | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- |
| Input `x` | `<BOS>` | 马 | 是 | 什 | 么 |
| Target `y` | 马 | 是 | 什 | 么 | ？ |

`<BOS>` marks the beginning of a sequence. The baseline uses $B=128$ sequences, $T=64$ positions, $V=324$ vocabulary entries and a hidden width of $D=256$. Follow [TransformerLM.forward](../../../Deep-Learning/04.Transformer/run/model.py) through the model.

| Code | Output shape | Purpose |
| --- | --- | --- |
| `self.embed(tokens)` | $128\times64\times256$ | Look up token vectors and add position information |
| `self.block(x)` | $128\times64\times256$ | Read the prefix, then transform the features at each position |
| `self.lm_head(x)` | $128\times64\times324$ | Score the 324 possible next tokens at every position |

[train_one](../main.py) uses cross-entropy. Assigning a higher probability to the correct token reduces the loss.

$$
\mathcal L=-\frac{1}{N}\sum_{i\in I}\log p_i(y_i),\qquad
p_i=\operatorname{softmax}(\mathrm{logits}_i).
$$

$I$ contains the $N$ positions whose targets differ from `-100`. $y_i$ is the correct token at position $i$, and $p_i(y_i)$ is its predicted probability. `F.cross_entropy` takes the scores and handles normalization and the logarithm internally.

```python
optimizer.zero_grad(set_to_none=True)
logits = model(x)
loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
loss.backward()
optimizer.step()
```

Clear old gradients, then use `flatten` to merge the batch and position axes. `backward()` computes gradients and AdamW updates the weights. During validation, `evaluate` runs with gradients disabled.

<br>

### How predictions change on one sentence

The first held-out text begins with “马是什么？马是常见的食草哺乳动物。” (What is a horse? A horse is a common herbivorous mammal.) `evaluate` reads two positions from the same forward pass. With `<BOS>` at index 0, index 2 points to the first “是” and index 11 to “食”.

```python
positions = [2, 11]
targets = y[0, positions]
probabilities = logits[0, positions].softmax(dim=-1)
correct = probabilities.gather(1, targets[:, None])
```

`softmax` turns 324 scores into probabilities. `gather` selects the target characters “什” and “草”. These are the four-layer baseline results for seed 42, saved under `example_probabilities` in the first `Base` trial. The last column averages token loss across all 128 validation texts.

| Updates | “什” after “马是” | “草” after “马是什么？马是常见的食” | Validation loss |
| ---: | ---: | ---: | ---: |
| 0 | 0.301% | 0.219% | 5.9573 |
| 6 | 41.985% | 4.216% | 3.0839 |
| 16 | 50.871% | 40.674% | 1.7401 |
| 32 | 72.166% | 90.748% | 0.8901 |
| 64 | 81.186% | 98.994% | 0.3962 |
| 96 | 68.846% | 99.638% | 0.3085 |
| 128 | 58.361% | 99.826% | 0.2911 |
| 160 | 66.596% | 99.856% | 0.2875 |

**Why does the probability of “什” fall again?** Among 109 training texts beginning with “马是”, 74 continue with “什” and 35 with “常”. The observed share of “什” is $74/109\approx67.9\%$. The model ends at 66.6%, leaving probability for other plausible answers. All 47 training texts with the longer prefix continue with “草”. Its final predicted probability reaches 99.856%.

These examples reflect the patterns in the synthetic corpus. Consider alternative continuations when interpreting one position and use the full validation loss to assess overall learning.

<br>

## 3. Change one setting at a time

The [shared configuration](../../configs.json) defines the baseline. [architectures](../main.py) copies it and replaces one key with a [candidate](../configs.json). `L2` changes only the layer count. `H2` changes only the head count.

```python
variants[f"{prefix}{value}"] = {**base, key: value}
```

<br>

### 3.1 Depth L

[build_model](../../training.py) uses `nn.Sequential(model.block, *extra)` to stack blocks. Each has its own attention and feed-forward weights. Going from two to eight blocks increases the number of transformations on both the forward and backward passes.

<br>

### 3.2 Width D

`width` counts features at one position. The feed-forward network expands from $D$ to $4D$ features and projects back to $D$. Doubling the width doubles both dimensions of a $D\times4D$ matrix and quadruples its weight count.

$$
P=2VD+V+2D+L(12D^2+13D).
$$

$P$ is the parameter count from `sum(p.numel() for p in model.parameters())`. Token embeddings and the output projection each contribute $VD$, with $V$ output biases and $2D$ parameters for the final normalization. Each block has $4D^2$ attention weights, $8D^2$ feed-forward weights and $13D$ bias and normalization parameters. Positional encodings are fixed.

<br>

### 3.3 Head count H

In `CausalSelfAttention`, `head_dim = width // num_heads` divides the width across $H$ heads. Each receives $d=D/H$ features, so $H$ must divide $D$. With width 256, two, four and eight heads yield 128, 64 and 32 features per head. The projections keep the same total size.

The original attention implementation materializes a $B\times H\times T\times T$ score tensor. Each FP32 value takes four bytes, so a single score tensor requires $4BHT^2$ bytes. At two, four and eight heads that is 4, 8 and 16 MiB per layer. Memory can change while the parameter count stays fixed.

<br>

## 4. Run

From the repository root, use a CUDA-enabled PyTorch environment.

```bash
python AI-Infra/07.Transformer-Scaling/main.py
```

[Setup and metrics](../../README.en.md) · [Raw measurements](../output/results.json)

To try three layers, set `"layers": [3]`, `"width": []` and `"num_heads": []` in the local `configs.json`. Keep the seeds and evaluation steps. This runs only the baseline and `L3` and leaves the shared settings untouched.

<br>

## 5. RTX 5080 results

Seed 42 fixes the split and batch order for 1,920 training and 128 validation texts out of 2,048 synthetic examples. Initialization seeds 42, 43 and 44 give 21 runs. All use FP32, AdamW, a learning rate of $0.001$, batches of 128 and 160 updates. The starting variant rotates between passes.

After six warm-up steps, the 154 timed steps cover 935,045 valid tokens. Throughput and losses at each checkpoint are medians of three runs. Memory is the largest peak. Parentheses give the final loss range. Lower loss is better.

| Variant | Layers | Width | Heads | Parameters | Valid tokens/s | Peak MiB | Validation loss at step 160 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 4 | 256 | 4 | 3,325,764 | 473,691 | 687.5 | 0.2886 (0.2875–0.2891) |
| L2 | 2 | 256 | 4 | 1,746,244 | 847,456 | 397.1 | 0.2895 (0.2874–0.2912) |
| L8 | 8 | 256 | 4 | 6,484,804 | 256,219 | 1268.1 | 0.2891 (0.2869–0.2923) |
| D128 | 4 | 128 | 4 | 876,612 | 560,808 | 388.7 | 0.3144 (0.3134–0.3153) |
| D512 | 4 | 512 | 4 | 12,942,660 | 156,525 | 1375.6 | 0.2906 (0.2901–0.2941) |
| H2 | 4 | 256 | 2 | 3,325,764 | 392,890 | 671.5 | 0.2863 (0.2845–0.2900) |
| H8 | 4 | 256 | 8 | 3,325,764 | 408,666 | 719.5 | 0.2876 (0.2863–0.2910) |

| Top row shows throughput, peak memory and final loss. Bottom row tracks validation loss on a logarithmic scale |
| :---: |
| ![Performance of seven architectures and validation curves by depth, width and head count](../output/comparison.png) |

- **Start with L2 for fast iteration.** It reached 1.79 times the baseline throughput with 42.2% less peak memory. Its final loss range overlaps the baseline. [Full training optimization](../../09.Training-Optimization/docs/README.en.md) uses this model.
- **Read the curve before picking a width.** D512 had loss 0.5646 at step 32 against 0.8919 for the baseline. By step 160 those values were 0.2906 and 0.2886. The wider model improved faster per update early on, at a higher cost per update.
- **Check variation across seeds.** H2 had the lowest median final loss. The three head counts had overlapping ranges, so three seeds on one synthetic split leave the best head count uncertain.
