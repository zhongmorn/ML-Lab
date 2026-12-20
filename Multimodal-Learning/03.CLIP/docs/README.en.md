# CLIP | Retrieving photos and captions
[中文](README.md) | English

[Illustrated CLIP guide (PDF in Chinese, 10 pages)](CLIP-Guide.pdf) · Follow one photo from image-text matching to R@5.

<br>

## 1. Directory

```text
03.CLIP
├── main.py             # Run experiments and save results
├── requirements.txt    # Python dependencies
├── run
│   ├── configs.json    # Experiments, seeds and settings
│   ├── data.py         # Pair captions, cache features and split data
│   ├── encoders.py     # Extract image and sentence features
│   ├── model.py        # Projections and bidirectional loss
│   ├── train.py        # Train and select models on validation data
│   └── retrieval.py    # Rank matches, measure recall and correct scores
├── tools
│   └── plot.py         # Plot test recall and validation curves
└── output              # Experiment results
```

<br>

## 2. What does R@5 mean?

**Look at the first five results for each query. A single annotated match counts as a hit.** R@5 (Recall at 5) is the percentage of queries that yield a hit.

On the same test set, the original model reached **48.00%** for photo-to-caption and **39.36%** for caption-to-photo retrieval. With pretrained [CLIP](https://arxiv.org/abs/2103.00020), learned projections and score correction, the three-run means reached **94.40%** and **88.05%**.

| Direction | Candidate pool | Hit condition |
| --- | --- | --- |
| Photo to caption | 5,000 captions | At least one of the photo's five captions ranks in the top five |
| Caption to photo | 1,000 photos | The source photo ranks in the top five |

The first test photo shows two dogs playing in snow. Its captions have IDs 0 through 4. The original model returned `[4957, 4997, 4, 1878, 1774]`. Caption 4 ranked third, so this query contributed 0 to R@1 and 1 to R@5. A second matching caption in the top five would still count as one hit.

$$
\mathrm{R@}K=\frac{1}{N}\sum_{i=1}^{N}\mathbf{1}\{r_i\le K\}\times100\%.
$$

$N$ counts queries, $K$ is the cutoff, and $r_i$ is the one-based rank of the first correct result for query $i$. The indicator $\mathbf{1}$ is 1 when the condition holds and 0 otherwise. This is the [hit-based convention used in image–text retrieval](https://github.com/LAION-AI/CLIP_benchmark/blob/main/clip_benchmark/metrics/zeroshot_retrieval.py).

In [evaluate](../run/retrieval.py#L13), each row of `scores` represents a photo and each column a caption. The five captions of a photo are consecutive. Integer division by five maps a caption ID back to its photo ID.

```python
text_order = scores.argsort(dim=1, descending=True, stable=True)
image_order = scores.T.argsort(dim=1, descending=True, stable=True)
text_hits = text_order[:, :10] // 5 == ids[:, None]
image_hits = image_order[:, :10] == ids.repeat_interleave(5)[:, None]
```

In [recall](../run/retrieval.py#L7), `hits[:, :k].any(dim=1)` checks whether any of the first $k$ candidates is correct. Equal scores are ordered by the original candidate ID.

<br>

## 3. Why was the original recall limited?

The original CPU run trained for 15 epochs with seed 42. Validation selected epoch 7. A repeat reproduced both scores. Photo queries hit 480 out of 1,000 times (**48.00%**). Caption queries hit 1,968 out of 5,000 times (**39.36%**).

- **Large pools and strict labels.** Other photos can also show dogs in snow. Only the annotated source counts. Five random picks give about 0.5% recall in either direction.
- **Word counts discard order.** The original TF-IDF vectors are identical for `a dog is chasing a man` and `a man is chasing a dog`, although the direction of the action changes.
- **The original encoders had no joint image–text training.** The two projections had to align ResNet-18 classification features with TF-IDF vectors from just 6,000 training photos and their captions. We vary the image encoder, the text encoder and the use of joint pretraining separately.

[Data loading](../run/data.py#L26) follows the [Flickr8k](https://doi.org/10.1613/jair.3994) lists of 6,000 training, 1,000 validation and 1,000 test photos. The five captions stay with their photo. We checked all 8,000 image IDs and 40,000 pairings, then independently counted hits from per-query rankings in both directions.

<br>

## 4. How the code works

### 4.1 Encode the inputs

| Input | Encoder | Size | Representation |
| --- | --- | ---: | --- |
| Photo | [ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) | 512 | Pooled features before the classifier |
| Photo | [ResNet-50 V2 weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html) | 2,048 | Pooled features of a deeper image network |
| Text | [TF-IDF](../run/data.py#L63) | 3,291 | Frequency-weighted terms with a vocabulary fitted to training captions only |
| Text | [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | 384 | Mean of contextual token features, excluding padding |
| Both | [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) | 512 each | Image and text encoders pretrained jointly |

[center](../run/data.py#L93) subtracts the training mean $\mu$ from a feature vector $x$ and rescales the result to unit length. The transformed vector is $\tilde{x}$. Photos and captions each have their own training mean. Validation and test reuse those same means.

$$
\tilde{x}=\frac{x-\mu}{\lVert x-\mu\rVert_2}.
$$

```python
mean = features[:count].mean(dim=0)
return F.normalize(features - mean, dim=-1)
```

In the [MiniLM encoder](../run/encoders.py#L50), `mask` is zero at padding positions. The denominator counts only the tokens used in the average.

```python
states = model(**tokens).last_hidden_state
mask = tokens.attention_mask.unsqueeze(-1)
pooled = (states * mask).sum(dim=1) / mask.sum(dim=1)
```

<br>

### 4.2 Score photos against text

[MiniCLIP.project](../run/model.py#L25) uses projections $f,g$ to map image feature $x_i$ and caption feature $c_j$ into one space. The normalized vectors $v_i,t_j$ correspond to `visual` and `text`. Their dot product $S_{ij}$ is cosine similarity.

$$
v_i=\frac{f(x_i)}{\lVert f(x_i)\rVert_2},\qquad
t_j=\frac{g(c_j)}{\lVert g(c_j)\rVert_2},\qquad S_{ij}=v_i^\top t_j.
$$

```python
visual = F.normalize(self.image(photos), dim=-1)
text = F.normalize(self.text(captions), dim=-1)
```

```python
visual, text = self.project(photos, captions)
return visual @ text.flatten(0, 1).T
```

- The baseline projections start from random weights and output 128 features.
- [Frozen CLIP](../run/encoders.py#L68) compares its two 512-dimensional representations directly, with no Flickr8k training.
- [Tuned CLIP](../run/model.py#L7) adds a $512\times512$ matrix on each side. Identity initialization with `nn.init.eye_` preserves the initial features. Only the 524,288 new parameters change. Both original encoders stay frozen.

**How does dropout reduce overfitting?** Randomly hiding features during training encourages the model to use other clues. The [image branch](../run/model.py#L7) applies `nn.Dropout` before its original linear layer. Three variants mask image features, text features or both, using the same ResNet-18 and TF-IDF inputs.

```python
self.image = nn.Sequential(nn.Dropout(dropout), self.image)
```

$$
x'_k=\frac{m_k x_k}{1-p},\qquad m_k\sim\mathrm{Bernoulli}(1-p).
$$

Here $x_k$ is input feature $k$, $x'_k$ is its masked and rescaled value, and $p$ is `dropout`, set to $0.3$. The mask $m_k$ is zero with probability 30%. Retained values are divided by $0.7$ to preserve their expected value. After `model.eval()`, validation and test use all features unscaled.

<br>

### 4.3 Train with five captions per photo

[contrastive_loss](../run/model.py#L35) receives scores for $B$ photos and $5B$ captions. With $B=128$ the matrix is $128\times640$. The temperature $\tau$ is `temperature`. Dividing scores by a smaller temperature sharpens the softmax distribution.

```python
logits = scores / temperature
owners = torch.arange(batch, device=scores.device).repeat_interleave(5)
targets = F.one_hot(owners, batch).T.float() / 5
image_loss = F.cross_entropy(logits, targets)
text_loss = F.cross_entropy(logits.T, owners)
return (image_loss + text_loss) / 2
```

For two photos, `owners` is `[0,0,0,0,0,1,1,1,1,1]`. In the photo-to-caption direction, the first photo assigns 0.2 to each of its first five columns and zero to the rest. In the reverse direction each caption has one owner.

Let $P$ and $R$ be the row and column softmax probabilities of $S/\tau$. The set $M_i$ holds the five caption indices for photo $i$, and $o_j$ is the source image of caption $j$.

$$
\begin{aligned}
L_I&=-\frac{1}{5B}\sum_{i=1}^{B}\sum_{j\in M_i}\log P_{ij},\\
L_T&=-\frac{1}{5B}\sum_{j=1}^{5B}\log R_{o_j,j},\\
L&=(L_I+L_T)/2.
\end{aligned}
$$

The losses $L_I,L_T$ are `image_loss` and `text_loss`. The [training loop](../run/train.py#L12) uses Adam to minimize their mean $L$. Retrieval uses similarity directly because dividing by a common positive temperature leaves the ranking unchanged.

<br>

### 4.4 Downweight overly broad matches

A caption such as “a person outdoors” can match many images. Inspired by [querybank normalization](https://arxiv.org/abs/2112.12777), we use training queries to estimate how broadly each candidate matches.

In [popularity](../run/retrieval.py#L40), $c$ is a candidate and $r$ belongs to training bank $A$. The bank contains 6,000 training photos when ranking captions or 30,000 training captions when ranking photos. The correction temperature $T$ controls the influence of strong matches and is chosen separately from the training temperature $\tau$.

$$
b(c)=T\log\left(\frac{1}{\lvert A\rvert}\sum_{r\in A}\exp(c^\top r/T)\right),\qquad
S'_{ij}=S_{ij}-\lambda\big[b(v_i)+b(t_j)\big].
$$

```python
scores = candidates @ reference.T
return temperature * (torch.logsumexp(scores / temperature, dim=1) - log(len(reference)))
```

[Score correction](../run/retrieval.py#L66) produces $S'_{ij}$. The bias $b$ measures broad agreement and $\lambda$ is `weight`. For a fixed photo, $b(v_i)$ is constant across its row. Only $b(t_j)$ affects the order of the captions. The reverse holds for a fixed caption.

```python
test_scores -= weight * penalties(train, test, temp)
```

<br>

## 5. Results

### 5.1 Which changes improved R@5?

All methods use the same test split and full candidate pools. Trained rows report the mean over seeds 42, 43 and 44, followed by the sample standard deviation in percentage points. Frozen CLIP has no training randomness and is evaluated once.

| Method | Photo to caption R@5 | Caption to photo R@5 |
| --- | ---: | ---: |
| ResNet-18 + TF-IDF | 47.27% ± 0.76 | 39.11% ± 0.23 |
| Baseline + image dropout | 48.13% ± 1.18 | 40.57% ± 0.34 |
| Baseline + text dropout | 45.50% ± 2.21 | 38.41% ± 0.65 |
| Baseline + dropout on both sides | 47.73% ± 1.45 | 39.87% ± 0.50 |
| Baseline, centered and normalized | 47.40% ± 0.10 | 39.73% ± 0.28 |
| ResNet-50 + TF-IDF | 58.20% ± 0.26 | 50.95% ± 0.80 |
| ResNet-18 + MiniLM | 49.60% ± 0.66 | 43.98% ± 0.18 |
| ResNet-50 + MiniLM | 59.33% ± 0.93 | 54.67% ± 0.39 |
| Frozen CLIP | 91.90% | 80.80% |
| Frozen CLIP + score correction | 93.20% | 84.96% |
| CLIP + trained projections | 93.07% ± 0.15 | 87.36% ± 0.22 |
| **CLIP + trained projections + score correction** | **94.40% ± 0.10** | **88.05% ± 0.15** |

| Test R@5 for 12 methods on identical queries. The green highlight marks the validation choice. |
| :---: |
| ![Recall at five for both retrieval directions](../output/training.png) |

- **Dropout reduced overfitting.** Mean validation R@5 changed from 43.86% to 43.75% with text dropout, 45.09% with image dropout and 45.15% with dropout on both sides. The last two differed by just 0.06 percentage points. On the test set, image-only dropout scored higher.
- **The image encoder mattered more in this comparison.** Rows 5–8 all center and normalize their inputs. Relative to row 5, changing only the image encoder improved caption-to-photo recall by 11.22 percentage points. Changing only the text encoder improved it by 4.25 points.
- **Joint pretraining accounts for the largest gain.** Frozen CLIP already reached 80.80% caption-to-photo recall. Training the projections added 6.56 points and score correction added about 0.69 more.
- **More epochs alone did not fix the baseline.** Its selected epochs were 8, 8 and 4. Mean training loss fell from 4.07 in epoch 1 to 1.23 in epoch 30. Mean validation R@5 fell from 43.86% at the selected epochs to 39.66% at epoch 30. With dropout on both sides it was 44.26% at epoch 30.

Row 1 is the new baseline. The original 48.00% and 39.36% came from a single CPU run. The new GPU runs separate the shuffle generator from weight initialization, so all models see identical batches for a given seed.

<br>

### 5.2 Select settings on validation data

The [full configuration](../run/configs.json) comprised 51 runs on an RTX 5080 with Adam, batches of 128 photos and 30 epochs per run. Bidirectional recall gives equal weight to the two R@5 values.

1. The first eight groups use learning rate $0.001$ and temperature $0.07$. Three seeds per group give 24 training runs.
2. The [CLIP projections](../run/train.py#L49) use three learning rates and three temperatures across three seeds, giving 27 more runs. Each run keeps its best validation epoch. The highest mean validation score across seeds selects a learning rate of $3\times10^{-5}$ and temperature $0.02$.
3. [Score correction](../run/retrieval.py#L54) evaluates 16 settings each for frozen and tuned CLIP using existing features. Both select $T=0.02$ and $\lambda=0.75$. On tuned CLIP the mean validation score increases from 91.64% to 92.11%.

| Top row compares mean training loss and validation recall with and without dropout. Bottom row shows the CLIP parameter search and chosen epochs before correction. |
| :---: |
| ![Dropout comparison, CLIP parameter search and validation curves for three seeds](../output/validation.png) |

| Seed | Selected epoch | Corrected photo to caption R@5 | Corrected caption to photo R@5 |
| ---: | ---: | ---: | ---: |
| 42 | 16 | 94.50% | 87.88% |
| 43 | 27 | 94.40% | 88.16% |
| 44 | 27 | 94.30% | 88.12% |

<br>

### 5.3 Recall at 1, 5 and 10

| Selected method | R@1 | R@5 | R@10 |
| --- | ---: | ---: | ---: |
| Photo to caption | 80.67% | 94.40% | 97.07% |
| Caption to photo | 64.87% | 88.05% | 94.00% |

Score correction can move a match in either direction. Among the 5,000 caption queries for seed 42, 122 gained a top-five hit and 84 lost one. The total rose from 4,356 to 4,394, a net gain of 38. Across three runs, photo-to-caption R@10 dipped from 97.30% to 97.07%.

Two captions of the same photo can give very different ranks. For the first test photo, the final model with seed 42 ranked the source 21st for a caption about dogs in snow by a fence. It ranked the source first for a caption about two brown dogs play-fighting in snow. The latter supplies clues about number, color and action.

These results cover one fixed Flickr8k split. Variation across seeds reflects initialization or batch order. The evaluation cannot rule out exposure to similar photos during external pretraining. [All scores, epochs and example ranks](../output/results.json)

<br>

## 6. Run the experiment

Start at the repository root. The first full run downloads [Flickr8k](https://github.com/jbrownlee/Datasets/releases/tag/Flickr8k) ([non-commercial research and education](https://github.com/jbrownlee/Datasets/blob/master/Flickr8k_Dataset.names)) and pretrained weights, about 2 GB in total. Data and extracted features live in `.cache/ml-lab/flickr8k` under the home directory. PyTorch and Hugging Face cache model weights separately.

```bash
cd Multimodal-Learning/03.CLIP
python -m pip install -r requirements.txt
python main.py
```

With dependencies installed in the `RL` environment, run `conda run -n RL python main.py`. The program uses CUDA when available and otherwise runs on CPU.

To reproduce only the last two rows, replace these five entries in [configs.json](../run/configs.json) and keep the remaining settings. Leave all three seeds for three runs, or set `seeds` to `[42]` for a single run. Each run replaces the corresponding files in `output`.

```json
{
  "experiments": ["clip_tuned"],
  "clip_learning_rates": [0.00003],
  "clip_temperatures": [0.02],
  "correction_temperatures": [0.02],
  "correction_weights": [0.75]
}
```
