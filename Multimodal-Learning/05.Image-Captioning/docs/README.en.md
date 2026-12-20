# Image captioning | Describe the positions of two shapes
[中文](README.md) | English

<br>

## 1. Directory

```text
05.Image-Captioning
├── main.py             # Run the experiment and save results
├── requirements.txt    # Python dependencies
├── run
│   ├── configs.json    # Training settings
│   ├── data.py         # Render shapes and build captions
│   ├── model.py        # Encode pixels and decode words with a GRU
│   └── train.py        # Train and compare two color distributions
├── tools
│   └── plot.py         # Plot validation curves and same-color examples
└── output              # Experiment results
```

<br>

## 2. What you will learn

A red circle appears to the left of a blue square. Starting from a special token, the model writes `red circle left of blue square` one word at a time. If the circle is above the square, the caption becomes `red circle above blue square`.

| Stage | Input | Output |
| --- | --- | --- |
| Convolutional encoder | One $3\times32\times32$ RGB image | A 128-dimensional initial state |
| GRU decoder | Previous state and previous token | Updated state and 13 next-token scores |
| Generation | Select the highest scoring word at each step | Target length of five or six English words followed by an end marker |

If every training image contains two different colors, can the model describe two items of the same color? The two runs change only which color combinations are allowed during training.

<br>

## 3. How the code works

### 3.1 Pair each image with a sentence

[render](../run/data.py#L12) draws two nonoverlapping objects in red, green, blue or yellow. Each can be a circle, square or triangle. Size, brightness and center position vary. Horizontal captions start with the left object and vertical captions with the upper one.

[make_scenes](../run/data.py#L34) obtains the second color ID $c_2$ from the first ID $c_1$ and an offset $d$. The remainder keeps the result between 0 and 3.

$$
c_2=(c_1+d)\bmod 4.
$$

```python
first = torch.randint(4, (count,), generator=generator)
shift = torch.randint(*offsets, (count,), generator=generator)
colors = torch.stack((first, (first + shift) % 4), dim=1)
```

- `different_only` uses $d\in\{1,2,3\}$, so the colors always differ.
- `all_colors` uses $d\in\{0,1,2,3\}$. The colors match when $d=0$.

<br>

### 3.2 How the image influences each word

[Captioner.forward](../run/model.py#L20) extracts spatial features with two stride-two convolutions. Each side shrinks from 32 to 16 to 8. A linear layer and a tanh map the flattened $24\times8\times8$ features into a 128-dimensional initial state.

```python
hidden = self.encoder(images).unsqueeze(0)
states, _ = self.gru(self.words(prefix), hidden)
return self.output(states)
```

$$
h_0=f(I),\qquad h_t=\operatorname{GRU}(E[w_{t-1}],h_{t-1}),\qquad
p_t=\operatorname{softmax}(Wh_t+b).
$$

| Symbol | Code | Role |
| --- | --- | --- |
| $I,f,h_0$ | `images`, `self.encoder`, `hidden` | Image, encoder and initial state |
| $w_{t-1},E$ | `prefix`, `self.words` | Previous token at step $t$ and its 32-dimensional embedding table |
| $h_t$ | `states` | State updated from the previous state and token |
| $W,b,p_t$ | `self.output` and cross-entropy | Output weights, bias and next-token distribution |

The call to `unsqueeze(0)` adds the layer axis required by the single-layer GRU. Its 13-token vocabulary contains four colors, three shapes, `left`, `of`, `above` and three control tokens.

<br>

### 3.3 Shift the target by one token

[train_model](../run/train.py#L22) supplies the correct previous token during training, a technique called teacher forcing. The tokens `<bos>`, `<eos>` and `<pad>` mark the start, end and padding.

| Sequence | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Input | `<bos>` | red | circle | above | blue | square | `<eos>` |
| Target | red | circle | above | blue | square | `<eos>` | `<pad>` |

```python
logits = model(images, captions[:, :-1])
targets = captions[:, 1:]
loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=PAD)
```

$$
L=-\frac{1}{\lvert A\rvert}\sum_{(i,t)\in A}\log p_{i,t}(w_{i,t}).
$$

The set $A$ contains every non-padding target position in the batch. Its size $\lvert A\rvert$ counts valid tokens. The probability assigned to the correct token for image $i$ at step $t$ is $p_{i,t}(w_{i,t})$. There are six valid targets for a short sentence and seven for a long one, including the end marker.

<br>

### 3.4 Feed predictions back during generation

[generate](../run/model.py#L26) takes images alone. It starts with `<bos>` and feeds each predicted token back into the GRU. Decoding runs for up to seven positions per sentence. After `<eos>`, that sentence contributes only padding.

```python
state, hidden = self.gru(self.words(token), hidden)
token = self.output(state).argmax(dim=-1)
token = token.masked_fill(finished, PAD)
finished |= token == EOS
```

After `left`, the next token should be `of`. After `above`, the next token should be the second object's color.

<br>

## 4. Results

[Settings](../run/configs.json) use CPU, seed 42, Adam, learning rate $0.002$ and batches of 128 images. The runs start with identical weights and each generates 6,400 images per epoch for 12 epochs. Validation uses 800 fixed different-color scenes. Both models see the same 3,000 test scenes.

| Training pairs | Test pairs | Relation token | Exact matches | Exact accuracy |
| --- | --- | ---: | ---: | ---: |
| Different only | Different | 100.00% | 1,500/1,500 | 100.00% |
| Different only | Same | 100.00% | 1,494/1,500 | **99.60%** |
| All colors | Different | 100.00% | 1,500/1,500 | 100.00% |
| All colors | Same | 100.00% | 1,500/1,500 | **100.00%** |

| Validation exact accuracy and one test example per color, prioritizing errors by the different-only model |
| :---: |
| ![Generated captions and errors for both training conditions](../output/training.png) |

[Evaluation](../run/train.py#L9) checks all predicted tokens and the end position. The first model called a red square on the right a circle and a blue square at the bottom green. The runs differed by six same-color captions. These scores cover the two templates and three shapes used here. [History and examples](../output/results.json)

<br>

## 5. Run the experiment

Start at the repository root. The program generates all images and captions locally.

```bash
cd Multimodal-Learning/05.Image-Captioning
python -m pip install -r requirements.txt
python main.py
```

With the dependencies already installed in the `RL` environment, run `conda run -n RL python main.py` from the experiment directory.
