# Multimodal DQN
[中文](README.md) | English

A green agent moves through a $5 \times 5$ grid. The RGB image shows where the agent and the two targets are. The instruction `go to red` or `go to blue` tells it which target to reach. The two tasks can start with exactly the same image.

<br>

## Directory

```text
10.Multimodal-DQN
├── main.py            # Experiment entry point
├── requirements.txt  # Python dependencies
├── run/
│   ├── agent.py       # Image and text encoders, Q values, and updates
│   ├── configs.json   # Training and evaluation parameters
│   ├── environment.py # RGB grid, instruction tokens, and rewards
│   ├── plot.py        # Learning curve, evaluation, and trajectories
│   └── train.py       # Training and paired evaluation
└── output/            # Evaluation results
```

<br>

## 1. Observe the grid and read the instruction

A layout specifies distinct positions for the agent, the red target, and the blue target. The environment samples them anew in each training episode. The agent can move up, down, left, or right. An action that would leave the grid keeps the agent at the boundary.

| Network input | One observation | What the values represent |
| --- | --- | --- |
| `image` | $3\times5\times5$ | Value 1 in the red channel at the red target, green at the agent, and blue at the blue target. Background values are zero. |
| `tokens` | $3$ | `go to red` is `[0, 1, 2]` and `go to blue` is `[0, 1, 3]`. |

Entering the instructed target pays $+1$ and ends the episode. Entering the other target pays $-1$ and also ends the episode. Other moves cost $-0.02$, which gives the agent a reason to finish sooner. The 16-move cap stops the rollout. The environment generates the observations and rewards during interaction, so training starts without expert demonstrations. [Observation and reward code](../run/environment.py)

<br>

## 2. Combine both inputs to score four moves

Let $I$ be the image, $T$ be the three token IDs, and $o=(I,T)$ be the paired observation. The grid assigns each row and column a coordinate between $-1$ and $1$. Every channel has one active pixel, so weighting that grid by the pixel values and adding over the image reads out the active coordinate.

$$
p_c=\left(\sum_{i,j} I_{c,i,j}\rho_i,\ \sum_{i,j} I_{c,i,j}\kappa_j\right),
\qquad v=[p_{\mathrm{green}},\,p_{\mathrm{red}}-p_{\mathrm{green}},\,p_{\mathrm{blue}}-p_{\mathrm{green}}].
$$

Here $c$ selects the color channel, and $i,j$ select a row and column. The grids $\rho$ and $\kappa$ are `self.rows` and `self.columns`. The green pixel locates the agent. The two differences tell the network how far and in which direction each target lies. For example, if the agent is at the center with red on the left edge and blue on the right edge of the same row, the image features are $[0,0,\,0,-1,\,0,1]$. These six values come from the image pixels.

The embedding table $E$ (`self.words`) maps each token to eight learned values. Flattening in word order gives a 24-value vector $w$. Concatenating $v$ and $w$ yields 30 inputs to `head`.

$$
w=\operatorname{flatten}(E(T)),\qquad Q_\theta(o,\cdot)=f_{\mathrm{head}}([v,w]).
$$

The dot in $Q_\theta(o,\cdot)$ stands for all four moves. Each output estimates the discounted return of taking that move and then acting to maximize future return. The parameters of the embedding table and Q-value head together make up $\theta$.

```python
rows = (images * self.rows).sum(dim=(-2, -1))
columns = (images * self.columns).sum(dim=(-2, -1))
red, position, blue = torch.stack((rows, columns), dim=-1).unbind(dim=1)
image_features = torch.cat((position, red - position, blue - position), dim=1)
text_features = self.words(tokens.long()).flatten(start_dim=1)
return self.head(torch.cat((image_features, text_features), dim=1))
```

For a batch of size $B$, `image_features` has shape $(B,6)$, `text_features` has shape $(B,24)$, and the output has shape $(B,4)$. During training, the loop sometimes picks a random move to explore. When acting greedily, `Agent.act` takes the index of the largest Q value. The two fixed commands provide a small demonstration of visual-language grounding. [Q-network](../run/agent.py) · [Related work on task-oriented language grounding](https://arxiv.org/abs/1706.07230)

<br>

## 3. Learn Q values from experience

The replay buffer stores the image and instruction, the executed move $a$, its reward $r$, the next observation $o'$, and a termination flag $d$. The online network calls `gather` to pick the score $q$ for the saved move. The target network, whose weights $\bar\theta$ copy the online network periodically, supplies the next state's largest score. The fixed target $y$ for this update is

$$
q=Q_\theta(o,a),\qquad
y=r+\gamma(1-d)\max_{a'}Q_{\bar\theta}(o',a').
$$

$\gamma$ is the discount factor and $a'$ ranges over the four next moves. The flag $d$ is 1 when the agent enters either target, so $y=r$. If the rollout only reaches its move cap, $d=0$ and training still estimates the value of the resulting observation.

```python
q = self.online(images, tokens).gather(1, actions.long().unsqueeze(1)).squeeze(1)
with torch.no_grad():
    next_q = self.target(next_images, next_tokens).max(dim=1).values
    target = rewards + self.gamma * (~terminated) * next_q
loss = F.smooth_l1_loss(q, target)
```

The Smooth L1 loss is quadratic for small score errors and linear for large ones. For the default threshold of 1, let $\delta_i=q_i-y_i$ be the error for sample $i$ in the batch. The update averages these losses and uses Adam to adjust the online network.

$$
L=\frac{1}{B}\sum_{i=1}^B
\begin{cases}
\tfrac12\delta_i^2, & |\delta_i|<1,\\
|\delta_i|-\tfrac12, & |\delta_i|\geq1.
\end{cases}
$$

[Update code](../run/agent.py) · [Interaction and replay](../run/train.py) · [DQN paper](https://deepmind-media.storage.googleapis.com/dqn/DQNNaturePaper.pdf)

<br>

## 4. Test whether both inputs matter

Evaluation holds out layouts from training. Each layout is tested twice with the same starting image, once for each command. An episode succeeds if the agent reaches its instructed color. The paired score counts a layout only when both of its episodes succeed, so it directly checks whether changing the command can change the destination.

| Evaluation input | What the agent receives |
| --- | --- |
| Full input | Original image and instruction |
| No image | An all-zero image and the original instruction |
| Fixed text | Original image and the red instruction for both episodes. The reward still uses the original task. |

These probes modify the trained agent's inputs during evaluation. The all-zero image can be unlike its training observations, so interpret the scores as behavior under these interventions. [Paired evaluation code](../run/train.py)

<br>

## Run

Run these commands from the repository root.

```bash
cd Reinforcement-learning/10.Multimodal-DQN
python -m pip install -r requirements.txt
python main.py
```

The default run trains for 3,000 episodes on CPU with seed 42. The learning rate and evaluation size are in `run/configs.json`. [Configuration](../run/configs.json)

<br>

## Results

| Evaluation input | Reached instructed target | Wrong target | Timeout | Both instructions succeeded |
| --- | ---: | ---: | ---: | ---: |
| Before training, image + instruction | 22/256 (8.6%) | 22 | 212 | 0/128 |
| After training, image + instruction | 227/256 (88.7%) | 0 | 29 | 101/128 |
| After training, blank image | 28/256 (10.9%) | 29 | 199 | 1/128 |
| After training, fixed red instruction | 113/256 (44.1%) | 113 | 30 | 0/128 |

With both inputs, the agent reached the correct target for both commands in 101 layouts. All 29 failures with full inputs were timeouts. Both input probes use the same trained weights. This run uses seed 42 and two fixed instructions.

| Learning curve, input probes, and paired evaluation paths |
| :---: |
| ![Training success, evaluation success with different inputs, and two paths from the same layout](../output/training.png) |

The top-left plot tracks the rolling training success rate. The top-right plot compares the evaluation inputs. The bottom panels share the start and target positions and show one trajectory per instruction. [Detailed metrics](../output/results.json)
