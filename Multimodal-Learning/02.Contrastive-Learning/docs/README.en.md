# Cross-modal contrastive learning | Match speech to handwriting
[中文](README.md) | English

<br>

## 1. Directory

```text
02.Contrastive-Learning
├── main.py             # Run the experiment and save results
├── requirements.txt    # Python dependencies
├── run
│   ├── configs.json    # Training settings
│   ├── data.py         # Make spectrograms and sample pairs
│   ├── model.py        # Encode both inputs and compute contrastive loss
│   └── train.py        # Train the encoders and evaluate two choices
├── tools
│   └── plot.py         # Plot validation accuracy and distances
└── output              # Experiment results
```

<br>

## 2. What you will learn

Someone says “three”. Which handwritten image matches, 3 or 0? Train two encoders to map different inputs into a shared space where matching sounds and shapes are close.

| Input | Operation | Output |
| --- | --- | --- |
| One spoken English digit | Convert to a spectrogram and encode it | A 32-dimensional vector |
| Two handwritten digits | Apply the same image encoder to both | Two 32-dimensional vectors |
| Sound and image vectors | Compare the two distances | The closer image |

Audio comes from the [Free Spoken Digit Dataset v1.0.10](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/v1.0.10) ([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)). MNIST supplies independently collected handwriting. [draw_pairs](../run/data.py#L63) uses digit labels to select a matching image and a different digit. Neither encoder receives the labels.

<br>

## 3. From the equations to the code

### 3.1 Turn a sound into a picture

[spectrogram](../run/data.py#L16) scales the mono waveform by its largest absolute sample. At 8,000 samples per second, a 256-sample window spans 32 milliseconds. An 80-sample hop moves the window forward 10 milliseconds at a time.

```python
spectrum = torch.stft(signal, n_fft=256, hop_length=80, window=torch.hann_window(256),
                      return_complex=True)
energy = spectrum.abs().log1p()
```

Let $s_{f,t}$ be the complex value in `spectrum` at frequency $f$ and time $t$. Compress the magnitude as follows, then resize the result to $32\times32$.

$$
A_{f,t}=\log(1+\lvert s_{f,t}\rvert).
$$

<br>

### 3.2 Compare speech and handwriting

[DigitMatcher.forward](../run/model.py#L22) applies separate convolutional networks to speech and images. They have separate parameters and train together under one loss. Both candidates pass through the same image encoder. The code stacks the images along the batch dimension and splits the outputs afterward.

```python
sound = F.normalize(self.audio_encoder(audio), dim=1)
images = torch.cat((positive, negative), dim=0)
pos, neg = F.normalize(self.image_encoder(images), dim=1).chunk(2)
d_pos = (sound - pos).norm(dim=1)
d_neg = (sound - neg).norm(dim=1)
```

`F.normalize` gives each vector unit length. Here $a$ is `sound`, and $v_+$ and $v_-$ are `pos` and `neg`. A shorter Euclidean distance means a closer match.

$$
d_+=\lVert a-v_+\rVert_2,\qquad d_-=\lVert a-v_-\rVert_2.
$$

<br>

### 3.3 When to stop pushing a negative away

[contrastive_loss](../run/model.py#L31) computes the following loss per example and averages over the batch. The margin $m$ is 1.

$$
L=\frac{1}{2}\left[d_+^2+\max(0,m-d_-)^2\right].
$$

```python
return 0.5 * (d_pos.square() + F.relu(margin - d_neg).square()).mean()
```

The first term penalizes a distant positive. The second stops contributing once the negative is at least one unit away. The [training loop](../run/train.py#L19) clears the previous batch's gradients, backpropagates the current loss through both encoders and updates their weights with Adam.

```python
loss = contrastive_loss(d_pos, d_neg, config["margin"])
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

At prediction time, choose the closer image. The names `positive` and `negative` keep track of the correct candidate for [evaluation](../run/train.py#L8). Swapping the two images swaps the distances and leaves the nearer image unchanged.

For `3_yweweler_0.wav` the distances to 3 and 0 are 0.2781 and 0.9011. The model picks 3, yet the negative is still inside the margin. The example loss is $0.5(0.2781^2+0.0989^2)\approx0.0436$.

<br>

## 4. Results

The [speaker split](../run/data.py#L29) uses 2,000 recordings from four speakers for training, 500 from `theo` for validation and 500 from `yweweler` for testing. The first 5,000 MNIST training images form the validation pool. The remaining 55,000 supply training pairs. Test candidates come from the official test set. Only training pairs change each epoch.

The [configuration](../run/configs.json) uses CPU, seed 42, Adam, learning rate $0.001$, batches of 128 and 24 epochs. A choice counts as correct only if $d_+<d_-$.

| Same test recordings | Mean positive distance | Mean negative distance | Two-choice accuracy |
| --- | ---: | ---: | ---: |
| Before training | 1.3347 | 1.3362 | 251/500 (50.20%) |
| After training | 0.4302 | 0.7966 | 429/500 (85.80%) |

| Validation accuracy on the left and test distance distributions on the right |
| :---: |
| ![Matching spoken and handwritten digits](../output/training.png) |

Positive distances fell more. The distributions still overlap and the model missed 71 choices. This score covers a two-choice task with one held-out speaker. [Epoch metrics and digit examples](../output/results.json)

<br>

## 5. Run the experiment

Run from the repository root. The first run downloads the audio and digit images to `.cache/ml-lab` under your home directory.

```bash
cd Multimodal-Learning/02.Contrastive-Learning
python -m pip install -r requirements.txt
python main.py
```

With the preconfigured `RL` Conda environment, run `conda run -n RL python main.py` from the experiment directory.
