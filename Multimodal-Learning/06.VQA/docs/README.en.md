# Visual question answering | Which bar is taller?
[中文](README.md) | English

<br>

## 1. Directory

```text
06.VQA
├── main.py             # Run the experiment and save results
├── requirements.txt    # Python dependencies
├── run
│   ├── configs.json    # Training settings
│   ├── data.py         # Build charts and comparison questions
│   ├── model.py        # Match color words and compare bars
│   └── train.py        # Hold out red–blue queries and vary bar widths
├── tools
│   └── plot.py         # Compare two renderings and their answers
└── output              # Experiment results
```

<br>

## 2. What you will learn

The blue bar is 9 units high and the red bar is 4. Make red wider and blue thinner. The answer to “Is red taller than blue?” is still no. Can the model distinguish height from area?

| Component | Example | Purpose |
| --- | --- | --- |
| RGB pixels | A $3\times30\times48$ chart | Supply the colors and shapes of the four bars |
| Ordered color words | `[red, blue]` encoded as `[0, 2]` | Ask whether the first bar is taller |
| Output | A number from 0 to 1 | Estimated probability of yes |

The question has a fixed form. Swapping the words asks “Is blue taller than red?” The model receives pixels and color words. Height values are used to render charts and prepare answers.

<br>

## 3. How the code works

### 3.1 Balance the answers

[load_data](../run/data.py#L24) chooses four distinct heights from 1 through 9. The $\binom{9}{4}=126$ unordered sets are split before assigning heights to red, green, blue and yellow in all $4!=24$ permutations. The bar positions are shuffled independently.

| Split | Height sets | Charts | Questions per chart |
| --- | ---: | ---: | ---: |
| Train | 90 | 2,160 | 10 |
| Validation | 16 | 384 | 10 |
| Test | 20 | 480 | 12 |

There are 12 ordered pairs of different colors. The mask `UNSEEN` marks red versus blue and blue versus red, both excluded from training and validation. Each question has equal numbers of yes and no answers. A rule based only on the words scores 50%.

<br>

### 3.2 Why bar width matters

[render](../run/data.py#L14) allocates 12 columns per bar and draws three rows per height unit. A bar of height $h$ and pixel width $w$ has $3hw$ colored pixels and occupies $3h$ rows.

[ChartVQA.forward](../run/model.py#L11) uses the same model to compare two ways of reading a chart.

```python
if by_height:
    images = images.unflatten(-1, (4, 12)).amax(dim=-1)
pixels_per_unit = 3 if by_height else 18
features = self.pixels(images).sum(dim=(2, 3)) / pixels_per_unit
```

- **Count pixels.** Keep all pixels. A training bar is six pixels wide, so each unit of height covers $3\times6=18$ pixels.
- **Count occupied rows.** The call to `unflatten` divides the 48 columns into four slots. Taking `amax` across each slot's 12 columns collapses each bar to a single column. Each unit of height now covers three pixels.

Let $I_p$ be the RGB vector at position $p$ after preprocessing. The $1\times1$ convolution in `self.pixels` uses weights $W$, and `pixels_per_unit` gives $d$. The result is a 16-dimensional visual vector $v$. With no bias, black pixels contribute zero.

$$
v=\frac{1}{d}\sum_p\operatorname{ReLU}(WI_p).
$$

<br>

### 3.3 How words change the answer

```python
first, second = self.words(questions).unbind(dim=1)
return features @ (first - second).T
```

Color words $a,b$ index `self.words` to get 16-dimensional vectors $e_a,e_b$. Each word scores the chart. The difference $s$ corresponds to `logits` and $p$ estimates the probability that the first bar is taller.

$$
s=v^\top e_a-v^\top e_b,\qquad p=\frac{1}{1+\exp(-s)}.
$$

Swapping the colors changes $s$ to $-s$ and $p$ to $1-p$. Every chart uses distinct heights, so the reversed question has the opposite answer.

<br>

### 3.4 Learn the comparison

[Training](../run/train.py#L37) uses equal-width charts and the occupied-row branch. The label $y$ is 1 for yes and 0 for no. Binary cross-entropy averages the following loss across all questions in the batch.

$$
L=-y\log p-(1-y)\log(1-p).
$$

```python
logits = model(images[ids], words)
targets = answers[ids][:, ~UNSEEN].float()
loss = F.binary_cross_entropy_with_logits(logits, targets)
```

The loss function combines sigmoid and cross-entropy from raw score differences. At test time `logits > 0` gives yes, equivalent to $p>0.5$.

<br>

## 4. Results

[Settings](../run/configs.json) use CPU, seed 42, Adam, learning rate $0.01$, 128 charts per batch and 16 epochs. [Testing](../run/train.py#L13) changes only the bar widths and reading method, keeping the model weights fixed. Variable widths are independently sampled from 2, 4, 6, 8 and 10 pixels.

| Widths | Method | 4,800 familiar queries | 960 red–blue queries | All 5,760 |
| --- | --- | ---: | ---: | ---: |
| Fixed | Pixels | 100.00% | 97.71% | 99.62% |
| Fixed | Rows | 100.00% | 97.71% | 99.62% |
| Varied | Pixels | 82.17% | 80.63% | **81.91%** |
| Varied | Rows | 100.00% | 97.71% | **99.62%** |

| One red–blue question before and after changing bar widths, alongside accuracy for both methods |
| :---: |
| ![Effect of changing widths while holding heights fixed](../output/training.png) |

The example maximizes the probability gap between methods for a red-versus-blue question. Red has height 4 and width 10, while blue has height 9 and width 2. Red fills $4\times3\times10=120$ pixels and blue fills only $9\times3\times2=54$. Counting pixels gives 99.68% for “red is taller.” Counting occupied rows gives 0.04%.

The row method assumes four fixed slots and a plain background. Charts with legends, grid lines or overlapping bars require separate evaluation. [Predictions and training history](../output/results.json)

<br>

## 5. Run the experiment

Start at the repository root. All charts and answers are generated in memory.

```bash
cd Multimodal-Learning/06.VQA
python -m pip install -r requirements.txt
python main.py
```

With the dependencies already installed in the `RL` environment, run `conda run -n RL python main.py` from the experiment directory.
