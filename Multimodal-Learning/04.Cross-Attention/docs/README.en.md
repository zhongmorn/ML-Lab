# Cross-attention | Read a handwritten digit in a grid
[中文](README.md) | English

<br>

## 1. Directory

```text
04.Cross-Attention
├── main.py             # Run the experiment and save results
├── requirements.txt    # Python dependencies
├── run
│   ├── configs.json    # Training settings
│   ├── data.py         # Split digit images and assemble grids
│   ├── model.py        # Encode directions and positions, then classify digits
│   └── train.py        # Hold out one query and test localization and recognition
├── tools
│   └── plot.py         # Plot a grid, its attention map and test scores
└── output              # Experiment results
```

<br>

## 2. What you will learn

Given a grid and the words `bottom right`, find the lower-right cell and read its digit. The first test grid ends in 4, 5, 6, so the answer is 6.

| Input | Operation | Output |
| --- | --- | --- |
| Nine $8\times8$ handwritten images | Encode each image once | Nine visual vectors |
| One row word and one column word | Match the question to every cell | Nine attention weights summing to one |
| Weighted visual features | Recognize the digit | Scores for digits 0 through 9 |

Training covers eight positions, including `bottom left` and `top right`. The bottom-right image is always visible, but the question `bottom right` is held out. The test asks whether the model can combine two familiar words in a new way.

<br>

## 3. How the code works

### 3.1 Split the source images before building grids

[load_data](../run/data.py#L12) stratifies the 1,797 handwritten images in [scikit-learn Digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) into 1,257 training, 180 validation and 360 test images. Dividing by 16 scales intensities to the unit interval.

[make_grids](../run/data.py#L25) draws a digit independently for each cell, then picks an image of that digit. Digits can repeat. A source image can appear in several grids within its own split.

<br>

### 3.2 Match a question to the grid

[GridReader.forward](../run/model.py#L24) builds the query from words and the keys and values from images. This interaction between two types of input is cross-attention.

```python
rows, cols = words.T
queries = torch.cat((self.row_word(rows), self.col_word(cols)), dim=1)
values = self.visual(images)
keys = self.key(values)
if use_position:
    r, c = QUESTIONS.T
    keys = keys + torch.cat((self.row_pos(r), self.col_pos(c)), dim=1)
```

$$
q=[E_r(u);E_c(v)],\quad v_j=f(x_j),\quad
k_j=W_k v_j+b_k+[P_r(r_j);P_c(c_j)].
$$

| Symbol | Code | Meaning |
| --- | --- | --- |
| $q$ | `queries` | Look up row word $u$ and column word $v$ in $E_r,E_c$ and concatenate them into a 32-dimensional query |
| $v_j$ | `values` | Encoder $f$ maps image $x_j$ to a 96-dimensional value |
| $k_j$ | `keys` | `self.key` applies weights $W_k$ and bias $b_k$. Add position vectors from $P_r,P_c$ for cell coordinates $r_j,c_j$ |

The semicolon inside brackets denotes concatenation. Cells follow row-major order. The last cell, `bottom right`, has coordinates `[2, 2]`.

<br>

### 3.3 From attention weights to an answer

```python
scores = queries @ keys.transpose(1, 2) / math.sqrt(keys.size(-1))
attention = scores.softmax(dim=-1)
context = attention @ values
return self.classifier(context), attention
```

$$
s_j=\frac{q^\top k_j}{\sqrt{32}},\qquad
a_j=\frac{\exp(s_j)}{\sum_{m=1}^{9}\exp(s_m)},\qquad
z=\sum_{j=1}^{9}a_jv_j.
$$

The match score $s_j$ is scaled by the square root of the key dimension. The `softmax` normalizes across all nine cells indexed by $m$. Each weight $a_j$ scales a visual value. The resulting vector $z$ is `context`, which the classifier turns into ten scores.

On the first test grid, the bottom-right query assigns 72.87% to the bottom-right cell and 11.41% to the top-right cell. The model answers 6. These weights describe which cells supply information. A softmax over the ten classifier scores gives the digit probabilities.

<br>

### 3.4 Learn to locate cells from digit labels

The [training loop](../run/train.py#L32) uses all nine images but only the first eight questions and their answers.

```python
words = QUESTIONS[:-1]
logits, _ = model(images[ids], words)
targets = labels[ids, :-1]
loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
```

$$
L=-\frac{1}{8B}\sum_{n=1}^{8B}\log p_{n,y_n}.
$$

With $B$ grids, there are $8B$ questions. For question $n$, $y_n$ is the correct digit and $p_{n,y_n}$ is its predicted probability. Cross-entropy $L$ uses only digit labels. Gradients flow through `context` to the word embeddings, positions and image encoder.

<br>

## 4. Results

[Settings](../run/configs.json) use CPU, seed 42, Adam, learning rate $0.003$ and batches of 128 grids for 15 epochs. Each epoch draws 2,400 grids. Validation uses 300 fixed grids and testing uses 1,000.

| [Test](../run/train.py#L13) | Correct | Accuracy |
| --- | ---: | ---: |
| Eight familiar queries | 7,636/8,000 | 95.45% |
| Held-out bottom right | 950/1,000 | **95.00%** |
| All queries | 8,586/9,000 | **95.40%** |
| Remove position embeddings | 1,737/9,000 | 19.30% |
| Rotate queries one place, keep the original labels | 958/9,000 | 10.64% |

| First test grid, attention for the bottom-right query and digit accuracy |
| :---: |
| ![Digit grid and attention weights](../output/training.png) |

The largest weight selected the requested cell in 100% of the 9,000 questions. The model still misread 414 digits. For example, it read the top-center 1 as a 4 in the first grid. [Predictions and weights](../output/results.json)

<br>

## 5. Run the experiment

Start at the repository root. The digits are included with scikit-learn.

```bash
cd Multimodal-Learning/04.Cross-Attention
python -m pip install -r requirements.txt
python main.py
```

With the dependencies already installed in the `RL` environment, run `conda run -n RL python main.py` from the experiment directory.
