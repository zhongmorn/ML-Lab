# PyTorch Profiler | Where does a training step spend time?
[中文](README.md) | English

<br>

## 1. Directory

```text
06.Profiler
├── main.py             # Time stages, rank operators and plot results
└── output              # Experiment results
```

<br>

## 2. Time the three stages

The [Transformer](../../../Deep-Learning/04.Transformer/run/model.py) predicts the next token for 128 sequences of 64 positions each. First time the stages of a complete update. Then inspect the individual operations.

| Code in [update](../main.py) | Work | Result |
| --- | --- | --- |
| `optimizer.zero_grad(set_to_none=True)`, `model(x)`, `F.cross_entropy(...)` | Clear gradients, make predictions and score them | Per-position `logits` and scalar `loss` |
| `loss.backward()` | Propagate derivatives back through the model | A `.grad` tensor for each parameter |
| `optimizer.step()` | Apply the AdamW update | Weights for the next batch |

[stage_times](../main.py) records four [CUDA events](https://docs.pytorch.org/docs/2.11/generated/torch.cuda.Event.html) on one stream. `marks[0]` marks the start and `marks[1]` through `marks[3]` mark the ends of the three stages. After synchronization, `row[i].elapsed_time(row[i + 1])` returns the interval in milliseconds.

$$
t_i=e_{i+1}-e_i,\qquad p_i=\frac{\bar t_i}{\bar t_0+\bar t_1+\bar t_2}.
$$

$e_i$ is the event timestamp and $i=0,1,2$ indexes the stages. $\bar t_i$ is the mean duration over the timed updates. `share_pct` in `stages` reports $100p_i$. A stream interval can include gaps while the CPU submits work.

<br>

## 3. Trace an operator to a layer

An operator performs one computation, such as a matrix product. In a separate four-step pass, `top_operators` enables `record_shapes=True` in [PyTorch Profiler](https://docs.pytorch.org/docs/2.11/profiler.html). Recording shapes adds overhead, so this pass only identifies costly operations.

Consider `nn.Linear(width, 4 * width)` in [TransformerBlock.ffn](../../../Deep-Learning/04.Transformer/run/model.py). Flattening the batch and sequence axes gives $128\times64=8192$ rows. Each row expands from 256 to 1,024 features.

$$
Y=XW^\top+b,\qquad
\frac{\partial \mathcal L}{\partial X}=GW,\qquad
\frac{\partial \mathcal L}{\partial W}=G^\top X.
$$

$X$ is the input, $W$ is `Linear.weight`, $b$ is `Linear.bias` and $Y$ is the output. $\mathcal L$ is the loss, $G=\partial\mathcal L/\partial Y$ is the incoming gradient and $\top$ denotes transpose. The forward pass uses a biased matrix product. The backward pass normally needs products for both input and weight gradients.

| Operator | Share | Reading the shapes |
| --- | ---: | --- |
| `aten::mm` | 41.1% | Matrix multiplication, including input and weight gradients |
| `aten::addmm` | 30.8% | Matrix multiplication with a bias. The most expensive input group included $8192\times256$ and $256\times1024$ |
| `aten::bmm` | 4.1% | Batched matrix multiplication. Attention processes 128 sequences with four heads as 512 groups |

The denominator sums `self_device_time_total` across `aten::` operators. This counts GPU work attributed directly to each operator and avoids counting child calls twice. Many layers call `mm` and `addmm`, so their combined 71.9% spans the model.

<br>

## 4. Run

From the repository root, use a CUDA-enabled PyTorch environment.

```bash
python AI-Infra/06.Profiler/main.py
```

[Setup and metrics](../../README.en.md) · [Raw measurements](../output/results.json)

<br>

## 5. RTX 5080 results

The [shared settings](../../configs.json) use four layers, width 256, four heads, FP32 and AdamW. Each of six trials has six warm-up and 32 timed steps. The means below cover 192 timed steps. Validation loss after update 38 was 0.726479.

| Stage | ms/update | Stage share |
| --- | ---: | ---: |
| Forward and loss | 6.12 | 34.0% |
| Backward | 11.53 | 64.0% |
| AdamW update | 0.37 | 2.0% |

| Stage durations on the left and operator shares on the right have different denominators |
| :---: |
| ![Mean stage durations and the eight largest shares of ATen GPU self time](../output/comparison.png) |

One update took about 18.02 ms. Halving the AdamW time would save only about 0.18 ms. Try [fewer layers](../../07.Transformer-Scaling/docs/README.en.md) or [lower-precision matrix products](../../02.Mixed-Precision/docs/README.en.md) and check validation loss again.
