# KV Cache | 键值缓存
中文 | [English](README.en.md)

<br>

## 1. 目录

```text
05.KV-Cache
├── main.py             # 完整前缀推理、KV 缓存与逐词校验
├── configs.json        # 批量、生成长度和重复次数
└── output              # 实验结果
```

直接加载 [04.Transformer](../../../Deep-Learning/04.Transformer/docs/README.md) 的[单层模型权重](../../../Deep-Learning/04.Transformer/output/weights.pt)，读取[问题](../../../Deep-Learning/04.Transformer/data/eval.txt)「猫是什么？」。推理阶段只生成文字，不更新参数。

<br>

## 2. 上文算过一次，下一步能复用什么

提示词加起始标记共 6 个词元。每次选分数最高的下一个词元。第一步得到「猫」，第二步得到「属」。

| 预测目标 | 每次重算时输入 | 用缓存时新输入 | 本步可读的键值对 |
| --- | --- | --- | ---: |
| 猫 | `<BOS>猫是什么？` | `<BOS>猫是什么？` | 6 |
| 属 | `<BOS>猫是什么？猫` | `猫` | 7 |
| 于 | `<BOS>猫是什么？猫属` | `属` | 8 |

因果注意力让过去的位置看不到未来。加入一个新字时，过去的键 $K$ 和值 $V$ 仍然有效。缓存保存这些张量，当前查询 $q_t$ 仍要和全部历史键比较。$t$ 表示当前输入位置。

```python
chunk = tokens if cache is None else tokens[:, -1:]
logits, kv = forward_chunk(model, chunk, cache)
cache = kv if use_cache else None
```

[generate](../main.py#L46) 从空缓存开始。第一次处理完整提示词叫预填充。接下来逐词生成叫解码。生成 32 个词元时，关闭缓存一共要处理 $6+7+\cdots+37=688$ 个输入位置。开启缓存只新处理 $6+31=37$ 个。最后一个输出还没有作为输入送回模型。

<br>

## 3. 代码怎样复用键和值

### 3.1 对齐位置，再沿时间追加

[forward_chunk](../main.py#L16) 用 `offset` 记录已经缓存的长度。比如读完 6 个提示词元，最新的「猫」应取位置 6 的编码。若每次都从 0 开始，模型就会误解新字的位置。

```python
offset = 0 if cache is None else cache[0].size(2)
positions = model.position_encoding[offset:offset + length]
x = model.token_embedding(tokens) + positions
```

经过归一化和线性投影，最新位置产生查询 $q_t$、键 $k_t$ 和值 $v_t$。张量的四个维度依次是批量、注意力头数、序列长度、每头宽度。`dim=2` 沿序列方向追加。

$$
K_{1:t}=\operatorname{Concat}(K_{1:t-1},k_t),\qquad
V_{1:t}=\operatorname{Concat}(V_{1:t-1},v_t).
$$

```python
key = torch.cat((cache[0], key), dim=2)
value = torch.cat((cache[1], value), dim=2)
```

<br>

### 3.2 用最新查询读取上文

$q_t$ 决定要找什么，键负责匹配，值提供内容。$d=48$ 是每个头的宽度，$c_t$ 是按注意力权重加权得到的上下文向量。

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

输入整段时要遮住未来位置。只送入最后一个新字时，键值里只有过去和当前，已经没有未来位置需要遮挡。[KV 缓存原理](https://huggingface.co/docs/transformers/en/cache_explanation)

<br>

### 3.3 用多少显存换取复用

设层数为 $L$，批量为 $B$，键值头数为 $H$，缓存长度为 $T$，每个数占 $b$ 字节。系数 2 表示键和值各一份。缓存内容的字节数为

$$
M=2LBHTdb.
$$

这里 $L=H=1$。单条请求、37 个位置、FP32 每个数 4 字节，键和值合计 $2\times37\times48\times4=14{,}208$ 字节。实际峰值还包括模型和中间张量。代码使用 `torch.cat`，每次追加也有复制开销。

<br>

## 4. 运行

在仓库根目录使用装有 CUDA 版 PyTorch 的环境运行。

```bash
python AI-Infra/05.KV-Cache/main.py
```

[环境和指标说明](../../README.md) · [原始记录](../output/results.json)

<br>

## 5. RTX 5080 实测

[配置](../configs.json)中每条请求固定生成 32 个词元，128 条一组时重复同一个问题。预热后交替测试 8 次，每次连续生成 6 批，表中折算为一批的中位耗时和范围，包含提示词预填充。吞吐量统计整批生成的词元。

| 批量 | 缓存 | 每批毫秒（范围） | 每秒生成词元 |
| ---: | --- | ---: | ---: |
| 1 | 关闭 | 30.35（27.33–156.93） | 1,054 |
| 1 | 开启 | 23.42（19.76–64.20） | 1,367 |
| 128 | 关闭 | 38.83（25.65–44.33） | 105,490 |
| 128 | 开启 | 40.13（26.24–41.09） | 102,075 |

| full 每步重算整个前缀，KV 复用已经算出的键和值 |
| :---: |
| ![两种批量下的生成耗时与吞吐量](../output/comparison.png) |

[verify](../main.py#L59) 逐步对照原模型。两种批量下，开关缓存都生成了相同的 32 个词元，最大分数差约 $6.68\times10^{-6}$。单条请求的中位延迟下降 22.8%，每批 128 条时反而上升 3.3%。这次只生成 32 个词元，机器还有其他负载。两种批量下，开关缓存的耗时范围都有重叠。
