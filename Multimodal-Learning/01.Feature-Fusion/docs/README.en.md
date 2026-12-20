# Feature Fusion | Fashion-MNIST
[中文](README.md) | English

<br>

## 1. Directory

```text
01.Feature-Fusion
├── main.py              # Run experiments and save results
├── requirements.txt     # Python dependencies
├── run
│   ├── configs.json     # Split, training settings and pixel threshold
│   ├── data.py          # Extract shape attributes and mask the image
│   ├── model.py         # Encode, concatenate and classify features
│   └── train.py         # Train, evaluate and shuffle attributes
├── tools
│   └── plot.py          # Accuracy plots and example predictions
└── output               # Experiment results
```

<br>

## 2. Can three attributes help classify half an image?

The upper-half model classified test image `10` as a pullover. The fusion model also received three shape attributes from the lower half and identified the coat correctly. We will follow that example through both branches.

| Four examples from seed 42. Original shows the full item. Visible shows the pixels the fusion model receives. Green marks correct predictions and red marks errors. |
| :---: |
| ![Examples where fusion corrected an error, introduced an error, or agreed with the upper-half model](../output/examples.png) |

[Fashion-MNIST](https://arxiv.org/abs/1708.07747) provides grayscale images and category labels. Two parts of the same image simulate an image paired with structured attributes. The attribute extractor uses only lower-half pixels and never reads the class label. At inference, someone with only the top half would need to supply the three attributes separately.

<br>

## 3. From inputs to a prediction

### 3.1 Turn the lower half into three IDs

[lower_coverage](../run/data.py#L14) takes pixel values scaled to $[0,1]$. It treats pixels at or above $0.2$ as foreground and computes the fraction of foreground pixels in three regions. Indices start at zero.

```python
lower = (images[:, 14:] >= threshold).float()
overall = lower.mean(dim=(1, 2))
center = lower[:, :, 12:16].mean(dim=(1, 2))
bottom = lower[:, 7:].mean(dim=(1, 2))
```

| Attribute | Region in the original image | Coverage for image 10 | Level |
| --- | --- | ---: | --- |
| `overall` | Lower half, rows 14–27 | $205/392\approx52.3\%$ | Medium |
| `center` | Middle four columns of the lower half, columns 12–15 | $32/56\approx57.1\%$ | Medium |
| `bottom` | Last seven rows, rows 21–27 | $63/196\approx32.1\%$ | Low |

[encode](../run/data.py#L23) converts each fraction $r$ to an ID $a$. The indicator $\mathbf{1}[\cdot]$ adds one when its condition is true and zero otherwise.

$$
a=1+\mathbf{1}[r\geq 1/3]+\mathbf{1}[r\geq 2/3].
$$

```python
attributes = 1 + (ratios >= 1 / 3).long() + (ratios >= 2 / 3).long()
```

Low, medium and high map to 1, 2 and 3. This coat gets `[2, 2, 1]`. ID 0 represents a missing attribute in the control groups.

<br>

### 3.2 Where do the features meet?

[select_inputs](../run/data.py#L54) masks the lower half with `upper[:, 14:] = 0`. The image branch still receives a $28\times28$ image. The attribute branch receives just three IDs.

```text
Masked image → flatten to 784 values → Linear + ReLU → 64 features ─┐
                                                                    ├→ concatenate 76 → 64 → 10 scores
Three IDs    → look up four values per ID → flatten  → 12 features ─┘
```

In [FeatureFusion.forward](../run/model.py#L19), the first two lines encode the inputs separately. The third joins them. The last passes the result to the classifier.

```python
image_features = self.image_encoder(images)
attr_features = self.embedding(attributes).flatten(1)
features = torch.cat((image_features, attr_features), dim=1)
return self.classifier(features)
```

**Image branch.** The vector $x$ contains 784 flattened pixel values after masking. The image layer learns weights $W_v$ and bias $b_v$. ReLU sets negative values to zero and returns 64 values in `image_features`.

$$
v=\operatorname{ReLU}(W_vx+b_v).
$$

**Attribute branch.** `nn.Embedding(4, 4, padding_idx=0)` stores a table $E$ with four rows of four values. Row 0 stays at zero. Training updates the other rows. For image 10, the model looks up row 2 twice and then row 1. These are the rounded values learned with seed 42.

$$
\begin{aligned}
E[2]&=(-1.703,-0.383,1.415,-0.036),\\
E[1]&=(0.097,0.819,0.361,-0.541),\\
u&=\operatorname{Concat}(E[2],E[2],E[1]).
\end{aligned}
$$

The vector $u$ is `attr_features`. Identical IDs still occupy different positions, so the classifier can tell overall coverage from center coverage.

**Concatenation and classification.** `dim=1` joins the feature columns and preserves the batch size. The vector $z$ is `features`, $h$ is the hidden layer output and $s$ contains the ten class scores. Each layer has its own weights and bias, $W_1,b_1$ and $W_2,b_2$.

$$
z=\operatorname{Concat}(v,u)\in\mathbb{R}^{76},\qquad
h=\operatorname{ReLU}(W_1z+b_1),\qquad s=W_2h+b_2.
$$

<br>

### 3.3 How the model chooses a class and learns

[test](../run/train.py#L53) converts scores to probabilities with `logits.softmax(dim=1)`. The call `argmax(dim=1)` picks the class with the highest score. Here $p_k$ is the probability of class $k$, $j$ ranges over all classes and $\hat y$ is the predicted ID.

$$
p_k=\frac{\exp(s_k)}{\sum_{j=0}^{9}\exp(s_j)},\qquad
\hat y=\arg\max_k s_k.
$$

The model assigns image 10 a **78.33%** probability of being a coat and **17.88%** of being a pullover. The sneaker at index 167 also has IDs `[2, 2, 1]`, yet the fusion model mistakes it for an ankle boot. Three coarse measurements miss some details of the silhouette.

The [training loop](../run/train.py#L33) passes raw `logits` and true class IDs `labels` to cross-entropy. Let $B$ be the batch size, $y_i$ the true class of image $i$, and $p_{i,y_i}$ the probability assigned to that class. The mean loss is

$$
L=-\frac{1}{B}\sum_{i=1}^{B}\log p_{i,y_i}.
$$

For image 10, the true class is coat, so its individual loss is $-\log(0.7833047)\approx0.2442$. This test image illustrates the calculation and never contributes to a training update.

```python
logits = model(images[batch], attributes[batch])
loss = F.cross_entropy(logits, labels[batch])
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

`zero_grad()` clears the previous gradients. At the concatenation, `backward()` routes the first 64 gradient components to the image branch and the last 12 to the attribute branch. Adam updates both branches and the classifier. The thresholds for low, medium and high stay fixed.

<br>

## 4. Run the experiment

Start from the repository root. The script shares the [03.Classification](../../../Deep-Learning/03.Classification/docs/README.en.md) Fashion-MNIST cache and downloads missing data automatically.

```bash
cd Multimodal-Learning/01.Feature-Fusion
python -m pip install -r requirements.txt
python main.py
```

These runs used the CPU. If the `RL` Conda environment already has the dependencies, run `conda run -n RL python main.py` from the experiment directory.

The [configuration](../run/configs.json) fixes the split seed at 42. Each class contributes 5,400 training and 600 validation images. The official test set contains 10,000 images. For each training seed (42, 43, 44), the four models start from the same weights and see the same sample order. Each trains independently for 10 epochs with Adam, a batch size of 256 and a learning rate of $0.001$.

<br>

## 5. Results

The first four rows represent separately trained models. The last row reuses the trained fusion model and [shuffles attribute triples](../run/train.py#L108) at test time, keeping images, labels and weights fixed. Validation accuracy is the mean across seeds at epoch 10. The test columns report each seed and the mean.

| Input | Val. mean | Test 42 | Test 43 | Test 44 | Test mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Upper half | 82.30% | 81.94% | 81.23% | 81.05% | 81.41% |
| Attributes only | 33.46% | 33.75% | 33.77% | 33.75% | 33.76% |
| **Upper half + attributes** | **82.87%** | **82.57%** | **81.58%** | **81.36%** | **81.84%** |
| Full image | 86.97% | 86.62% | 86.50% | 87.02% | 86.71% |
| Upper half + shuffled attributes | — | 77.23% | 76.61% | 77.20% | 77.01% |

| The left panel compares mean validation accuracy. The right panel shows test means with one standard deviation across the three seeds. |
| :---: |
| ![Validation curves and test accuracies for the Fashion-MNIST fusion experiment](../output/training.png) |

Fusion gained **0.43 percentage points** over the upper half alone, an average of 43 additional correct predictions per 10,000 images. With seed 42, it corrected 332 errors and introduced 269. The examples above show the first test image in each outcome group.

Shuffling the attributes reduced accuracy by **4.82 percentage points** relative to matching them correctly. The model used the attributes, but they recovered only some of the missing details. The full image gave the highest accuracy. [See the epoch metrics, embeddings and predicted probabilities](../output/results.json)
