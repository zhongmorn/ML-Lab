# SDPA | Two implementations of causal attention
[中文](README.md) | English

<br>

## 1. Directory

```text
08.SDPA
├── main.py             # Attention paths, gradient checks and timings
├── configs.json        # Input shapes, warm-up and repetitions
├── plot.py             # Latency and memory comparison
└── output              # Experiment results
```

<br>

## 2. What attention returns

At each position the model weighs information from the prefix. Scaled dot product attention (SDPA) takes three tensors and returns a context vector per position.

| Input | Meaning | Name in the [original model](../../../Deep-Learning/04.Transformer/run/model.py) |
| --- | --- | --- |
| $Q$, `q` | What a position is looking for | `query` |
| $K$, `k` | The cues available at each position | `key` |
| $V$, `v` | The content to read | `value` |

The three inputs and output have shape $B\times H\times T\times d$. There are $B=8$ sequences, $H=4$ heads, $d=64$ features per head and $T$ positions. Random tensors isolate attention at lengths 64, 256 and 1,024. The original text model keeps its 64-token window.

<br>

## 3. Two implementations

### 3.1 Materialize scores and weights

$$
S=\frac{QK^\top}{\sqrt d},\qquad
A=\operatorname{softmax}(S+M),\qquad O=AV.
$$

$S$ contains scores between positions. $\top$ transposes the final two axes. Division by $\sqrt d$ controls the scale. Mask $M$ is negative infinity at future positions and zero elsewhere. Row-wise softmax yields weights $A$ and the weighted values give output $O$.

```python
scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
length = q.size(-2)
future = torch.ones(length, length, dtype=torch.bool, device=q.device).triu(1)
weights = scores.masked_fill(future, float("-inf")).softmax(dim=-1)
return weights @ v
```

In [explicit](../main.py), `future` marks positions above the diagonal. Suppose position two assigns scores $[0,0,9]$ to the first three positions. Masking the future gives $[0,0,-\infty]$ and weights $[0.5,0.5,0]$. With values $2,6,100$, the output is $0.5\times2+0.5\times6=4$. The future value 100 contributes nothing.

<br>

### 3.2 Let PyTorch select an implementation

```python
return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
```

`is_causal=True` limits access to the current and earlier positions. `dropout_p=0.0` disables dropout. [PyTorch SDPA](https://docs.pytorch.org/docs/2.11/generated/torch.nn.functional.scaled_dot_product_attention.html) selects an implementation based on its inputs. The `backend` probe recorded `aten::_scaled_dot_product_efficient_attention` at all three lengths.

The explicit `scores` tensor contains $BHT^2$ elements of two bytes each in BF16. Increasing length from 64 to 1,024 grows this one tensor from 0.25 MiB to 64 MiB. Weights, outputs and intermediate tensors for backward require more memory. Processing tiles can reduce storage for full matrices while still computing the pairwise interactions.

<br>

## 4. Check outputs and backward gradients

```python
output = attention(*inputs)
gradients = torch.autograd.grad(output, inputs, grad_outputs=upstream)
```

`inputs` holds $Q,K,V$. Both implementations receive the same simulated gradient `upstream` from the next layer. `forward_backward` returns the output and three input gradients. `check_precision` casts the same BF16 inputs to FP32 and runs the explicit path for reference.

$$
E(Z)=\frac{\lVert Z-Z_{\mathrm{ref}}\rVert_2}{\lVert Z_{\mathrm{ref}}\rVert_2}.
$$

$Z$ is the output or a query, key or value gradient. $Z_{\mathrm{ref}}$ is its FP32 reference. $\lVert\cdot\rVert_2$ is the square root of the sum of squared elements. `relative_l2` records four errors. Smaller values mean closer agreement. The largest error across lengths and methods was about 0.47%.

<br>

## 5. Run

From the repository root, use a CUDA-enabled PyTorch environment.

```bash
python AI-Infra/08.SDPA/main.py
```

[Setup and metrics](../../README.en.md) · [Raw measurements](../output/results.json)

<br>

## 6. RTX 5080 results

Seed 42 fixes the tensors. Each length uses ten warm-ups followed by eight alternating trials of 40 forward and backward passes per method. Times are medians of trial averages. Additional peak memory subtracts the inputs and upstream gradient already allocated. Speedup divides explicit time by SDPA time.

| Length | Explicit ms | SDPA ms | Speedup | Extra MiB, explicit | Extra MiB, SDPA |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 0.939 | 0.285 | 3.29× | 1.50 | 1.77 |
| 256 | 0.906 | 0.360 | 2.52× | 18.06 | 7.06 |
| 1,024 | 4.139 | 0.818 | 5.06× | 265.00 | 28.26 |

| Left shows forward plus backward time. Right shows memory above the input allocation |
| :---: |
| ![Time and additional memory for explicit attention and SDPA at three lengths](../output/comparison.png) |

At length 64, SDPA ran faster but used 1.77 MiB of additional memory compared with 1.50 MiB. At length 1,024 it reduced additional peak memory by 89.3%. This comparison excludes embeddings, feed-forward layers and the optimizer. The [next experiment](../../09.Training-Optimization/docs/README.en.md) measures a complete model update.
