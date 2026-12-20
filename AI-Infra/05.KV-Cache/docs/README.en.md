# KV cache | Reusing attention keys and values
[中文](README.md) | English

<br>

## 1. Directory

```text
05.KV-Cache
├── main.py             # Full-prefix decoding, KV caching and token checks
├── configs.json        # Batches, length and repeats
└── output              # Experiment results
```

Load the [single-layer weights](../../../Deep-Learning/04.Transformer/output/weights.pt) from [04.Transformer](../../../Deep-Learning/04.Transformer/docs/README.en.md) and read the [prompt](../../../Deep-Learning/04.Transformer/data/eval.txt) “猫是什么？” (“What is a cat?”). Inference generates text with fixed weights.

<br>

## 2. Which parts of the prefix can we reuse?

The prompt has six tokens including the start marker. Greedy decoding selects the highest-scoring next token. The first step emits 猫, the second 属.

| Next token | Full input without caching | New input with caching | Available key-value pairs |
| --- | --- | --- | ---: |
| 猫 | `<BOS>猫是什么？` | `<BOS>猫是什么？` | 6 |
| 属 | `<BOS>猫是什么？猫` | `猫` | 7 |
| 于 | `<BOS>猫是什么？猫属` | `属` | 8 |

Causal attention prevents earlier positions from seeing the future. When a token arrives, earlier keys $K$ and values $V$ remain valid. The cache stores them. The current query $q_t$ still compares against all previous keys, with $t$ denoting the current input position.

```python
chunk = tokens if cache is None else tokens[:, -1:]
logits, kv = forward_chunk(model, chunk, cache)
cache = kv if use_cache else None
```

[generate](../main.py#L46) starts with an empty cache. Processing the prompt is called prefill. Producing subsequent tokens is decoding. For 32 generated tokens the full path processes $6+7+\cdots+37=688$ input positions. The cached path processes $6+31=37$ new positions. The last output has yet to be fed back into the model.

<br>

## 3. How the code reuses keys and values

### 3.1 Align positions and append along the time axis

[forward_chunk](../main.py#L16) uses `offset` for the cached length. After the six prompt tokens, the new 猫 must use position 6. Restarting at position 0 would give it the wrong position encoding.

```python
offset = 0 if cache is None else cache[0].size(2)
positions = model.position_encoding[offset:offset + length]
x = model.token_embedding(tokens) + positions
```

Normalization and projection produce the new query $q_t$, key $k_t$ and value $v_t$. The axes are batch, heads, sequence length and head width. `dim=2` appends positions along the sequence.

$$
K_{1:t}=\operatorname{Concat}(K_{1:t-1},k_t),\qquad
V_{1:t}=\operatorname{Concat}(V_{1:t-1},v_t).
$$

```python
key = torch.cat((cache[0], key), dim=2)
value = torch.cat((cache[1], value), dim=2)
```

<br>

### 3.2 Read the history with the latest query

The query $q_t$ describes what to find. Keys determine matches and values supply content. With head width $d=48$, the attention-weighted context $c_t$ is

$$
c_t=\operatorname{softmax}\left(\frac{q_tK_{1:t}^{\mathsf T}}{\sqrt d}\right)V_{1:t}.
$$

```python
scores = (query @ key.transpose(-2, -1)) / math.sqrt(attention.head_dim)
if length > 1:
    future = torch.ones(length, offset + length, dtype=torch.bool, device=x.device).triu(offset + 1)
    scores = scores.masked_fill(future, float("-inf"))
context = scores.softmax(dim=-1) @ value
```

Full prefixes require a causal mask. For a single new token the cache contains only past and current positions, so there are no future positions to hide. [How KV caching works](https://huggingface.co/docs/transformers/en/cache_explanation)

<br>

### 3.3 Memory cost of reuse

Let $L$ be the layer count, $B$ the batch size, $H$ the number of key-value heads, $T$ the cached length and $b$ the bytes per number. The factor of two accounts for both keys and values. Cache contents occupy

$$
M=2LBHTdb.
$$

Here $L=H=1$. For one request, 37 positions and four-byte FP32 values, keys and values take $2\times37\times48\times4=14{,}208$ bytes. Peak allocation also includes the model and intermediate tensors. This implementation copies data when appending with `torch.cat`.

<br>

## 4. Run

From the repository root, use a CUDA-enabled PyTorch environment.

```bash
python AI-Infra/05.KV-Cache/main.py
```

[Setup and metrics](../../README.en.md) · [Raw measurements](../output/results.json)

<br>

## 5. RTX 5080 results

The [settings](../configs.json) fix the output length at 32 tokens per request. A batch of 128 repeats the same prompt. After warm-up we alternate modes for eight trials, each with six generations. Latency shows the median and range per batch including prefill. Throughput counts new tokens across the whole batch.

| Batch | Cache | ms/batch (range) | Generated tokens/s |
| ---: | --- | ---: | ---: |
| 1 | Off | 30.35 (27.33–156.93) | 1,054 |
| 1 | On | 23.42 (19.76–64.20) | 1,367 |
| 128 | Off | 38.83 (25.65–44.33) | 105,490 |
| 128 | On | 40.13 (26.24–41.09) | 102,075 |

| Full recomputes the prefix each step. KV reuses keys and values from earlier positions. |
| :---: |
| ![Generation time and throughput with both batch sizes](../output/comparison.png) |

[verify](../main.py#L59) checks each step against the original model. With both batch sizes the two paths emitted the same 32 tokens as the original. The maximum absolute logit difference was about $6.68\times10^{-6}$. For one request, caching reduced median latency by 22.8%. For 128 requests, median latency rose by 3.3%. Both pairs of timing ranges overlap. The 32-token batches were short and the system was also handling other work.
