# ACT (Action Chunking with Transformers)
[中文](README.md) | English

Predict several actions at once from the current position and goal. The original ACT paper studies bimanual manipulation. This experiment applies its action chunking and conditional variational autoencoder to 2D reaching. [ACT paper](https://arxiv.org/abs/2304.13705)

<br>

## Directory

```text
02.ACT
├── main.py             # Experiment entry point
├── requirements.txt    # Python dependencies
├── run
│   ├── agent.py        # Transformer policy and CVAE loss
│   └── configs.json    # Training and action-chunk settings
└── output              # Experiment results
```

BC and ACT use the same environment, expert, and evaluation procedure. [Shared experiment code](../../experiment.py)

<br>

## 1. Prepare a training sample

At step $t$, the car is at $p_t=(x_t,y_t)$ and the goal is $g=(g_x,g_y)$. The observation $o_t=(x_t,y_t,g_x,g_y)$ is four numbers. An action $a_t=(a_{t,x},a_{t,y})$ is two numbers in $[-1,1]$. Each time the environment applies an action, it scales the two components by $0.15$ to get the actual displacement and clips the new position to $[-1,1]^2$.

$$
a_t^*=\operatorname{clip}\!\left(\frac{g-p_t}{0.15},-1,1\right),\qquad
p_{t+1}=\operatorname{clip}(p_t+0.15a_t,-1,1).
$$

The first equation is the scripted expert in `demonstrations`. The star on $a_t^*$ marks an expert action. The second equation is `step`. It applies to expert actions and model predictions. `clip` applies the bounds to each coordinate separately. [Expert actions](../../experiment.py#L34) · [Environment step](../../experiment.py#L29)

The default chunk length is $K=8$ (`chunk_size`). A training sample pairs $o_t$ with the expert actions from step $t$ through step $t+7$ **in the same trajectory**. Start at $(0,0)$ with goal $(0.51,0.30)$. The expert reaches that goal in four steps.

| Chunk slot | Position before the move | Expert action | Position after the move |
| --- | --- | --- | --- |
| 0 | $(0,0)$ | $(1,1)$ | $(0.15,0.15)$ |
| 1 | $(0.15,0.15)$ | $(1,1)$ | $(0.30,0.30)$ |
| 2 | $(0.30,0.30)$ | $(1,0)$ | $(0.45,0.30)$ |
| 3 | $(0.45,0.30)$ | $(0.4,0)$ | $(0.51,0.30)$ |
| 4 through 7 | | $(0,0)$ padding | |

The first sample from this trajectory has `valid = [True, True, True, True, False, False, False, False]`. The last four slots carry zeros so every chunk has the same shape. The mask identifies the slots with expert actions.

```python
sequence = actions[index:index + chunk_size]
length = len(sequence)
chunk = np.zeros((chunk_size, 2), dtype=np.float32)
chunk[:length] = sequence
observations.append(state)
targets.append(chunk)
masks.append(np.arange(chunk_size) < length)
```

When the data loader groups $B$ samples, it passes these tensors to `Agent.loss`. The first dimension throughout the model is the batch size $B$.

| Tensor | Shape | Contents |
| --- | --- | --- |
| `states` | $(B,4)$ | Current positions and goals |
| `actions` | $(B,8,2)$ | Expert action chunks including padding |
| `valid` | $(B,8)$ | Which positions contain expert actions |
| `prediction` | $(B,8,2)$ | Eight predicted actions per sample |

During execution, the model gets only the current observation from the environment. Its output keeps the same shape with $B=1$. [Chunk construction](../../experiment.py#L49) · [Configuration](../run/configs.json)

<br>

## 2. Encode the demonstration as a latent vector

During training, the conditional variational autoencoder (CVAE) has an encoder that reads the observation and demonstrated action chunk. It uses them to produce a latent vector $z$ with eight components. This vector can summarize how the expert moved during the chunk.

In `encode_style`, a token is a vector of width $32$. `posterior_state` maps each observation from four numbers to one token. `posterior_action` maps each of the eight actions from two numbers to one token. The model prepends a learned summary token, so `[summary, state, eight actions]` gives a tensor of shape $(B,10,32)$.

```python
summary = self.summary.expand(states.size(0), -1, -1)
state = self.posterior_state(states).unsqueeze(1)
action_tokens = self.posterior_action(actions)
tokens = torch.cat((summary, state, action_tokens), dim=1)
```

`posterior_positions` adds a learned vector at each slot to give the encoder information about order. For this Transformer mask, `True` means an entry is hidden from attention. `always_visible` supplies the two `False` entries for the summary and state, and `~valid` masks padded actions.

```python
always_visible = valid.new_zeros((states.size(0), 2))
padding = torch.cat((always_visible, ~valid), dim=1)
encoded = self.posterior(tokens + self.posterior_positions, src_key_padding_mask=padding)
return self.style_distribution(encoded[:, 0]).chunk(2, dim=-1)
```

`encoded[:, 0]` selects the summary after it has attended to the state and valid actions. `style_distribution` maps its $32$ values to $16$. `chunk(2, dim=-1)` gives a mean $\mu$ and log variance $\ell$ of shape $(B,8)$ each. The model draws the latent vector using the following formula.

$$
z=\mu+\exp(\ell/2)\odot\epsilon,\qquad \epsilon\sim\mathcal N(0,I).
$$

$\exp(\ell/2)$ gives the standard deviation in each dimension. $\epsilon$ is standard normal noise, $I$ is the identity matrix, and $\odot$ is elementwise multiplication. The corresponding code names are `style` ($z$), `mean` ($\mu$), `log_var` ($\ell$), and `noise` ($\epsilon$).

```python
mean, log_var = self.encode_style(states, actions, valid)
noise = torch.randn_like(mean)
style = mean + (0.5 * log_var).exp() * noise
prediction = self.decode_actions(states, style)
```

The random draw is in `noise`. The calculation after that keeps the path from the action loss back to `mean` and `log_var` differentiable, so the encoder can learn from the action predictions. [Encoder](../run/agent.py#L42) · [Sampling](../run/agent.py#L62)

<br>

## 3. Decode all eight actions in one pass

The decoder conditions on the observation and $z$. `state_token` maps the observation to a vector of width $32$, and `style_token` maps $z$ to the same width. `torch.stack` makes these the two context tokens. `context_encoder` lets the tokens exchange information and returns `memory` of shape $(B,2,32)$.

```python
context = torch.stack((self.state_token(states), self.style_token(style)), dim=1)
memory = self.context_encoder(context)
queries = self.action_queries.expand(states.size(0), -1, -1)
return self.action_head(self.decoder(queries, memory)).tanh()
```

**Eight learned queries give the decoder eight output slots.** The query $q_j$ asks for the action $j$ steps from now, starting at $j=0$. The model learns these queries along with its other weights. `expand` gives the same initial queries to each sample, producing $(B,8,32)$. Inside the decoder, self-attention exchanges information between slots and cross-attention lets each slot read the state and latent context. All query slots are passed through the decoder together in this implementation.

$$
\begin{aligned}
M &= \operatorname{ContextEnc}\bigl([f_o(o_t),f_z(z)]\bigr),\\
(h_0,\ldots,h_7) &= \operatorname{Decoder}\bigl([q_0,\ldots,q_7],M\bigr),\\
\hat a_{t+j\mid t} &= \tanh(W_a h_j+b_a),\qquad j=0,\ldots,7.
\end{aligned}
$$

$f_o$ and $f_z$ are `state_token` and `style_token`. $M$ is `memory`. Each $h_j$ is a 32-number decoder output, giving $(B,8,32)$ in total. The shared `action_head` uses weights $W_a$ and bias $b_a$ to map each slot from $32$ numbers to $2$. `tanh` bounds the action components. The notation $\hat a_{t+j\mid t}$ means “the action for step $t+j$ predicted using the observation at step $t$.” The resulting complete chunk is shaped $(B,8,2)$. [Queries and action head](../run/agent.py#L27) · [Decoder](../run/agent.py#L55)

<br>

## 4. Compare the predictions with the demonstration

Training minimizes the mean absolute prediction error on valid slots, plus a penalty on the encoder's Gaussian.

$$
L=L_{\mathrm{act}}+\lambda L_{\mathrm{KL}},\qquad
L_{\mathrm{act}}=\frac{\sum_{b,j}m_{b,j}\lVert\hat a_{b,j}-a^*_{b,j}\rVert_1}{2\sum_{b,j}m_{b,j}}.
$$

$b$ indexes samples and $j$ indexes slots in the chunk. $\hat a_{b,j}$ and $a^*_{b,j}$ are the predicted and expert actions. The $L^1$ norm adds the absolute errors of two coordinates, so the denominator counts two components for each valid action. $m_{b,j}$ is 1 for a valid action and 0 for padding. In the four-action example, if the fourth prediction were $(0.6,0)$ and the first three were exact, the reconstruction loss for that sample alone would be $0.2/(4\times 2)=0.025$.

```python
error = (prediction - actions).abs().mean(dim=-1)
reconstruction = error.masked_fill(~valid, 0).sum() / valid.sum()
```

`mean(dim=-1)` averages the two coordinates first. `masked_fill` zeroes the errors at padded slots. The final division averages over valid steps in the batch.

$$
L_{\mathrm{KL}}=\frac{1}{2B}\sum_{b=1}^{B}\sum_{d=1}^{D}
\left(\mu_{b,d}^2+\exp(\ell_{b,d})-1-\ell_{b,d}\right).
$$

This is the KL divergence from the encoder's Gaussian to the standard normal prior, averaged across samples. The latent dimension is $D=8$ and $d$ indexes its coordinates. At execution time the expert chunk is unavailable. The penalty encourages the encoder distribution to stay close to a known prior whose center $z=0$ is available at execution time.

```python
kl = 0.5 * (mean.square() + log_var.exp() - 1 - log_var).sum(dim=-1).mean()
return reconstruction + self.kl_weight * kl
```

`sum(dim=-1)` adds the terms across latent coordinates and `mean()` averages over the batch. The configuration sets `kl_weight` to $\lambda=0.01$. [Loss implementation](../run/agent.py#L62)

<br>

## 5. Execute four actions, then observe again

At execution time, `predict` fills `style` with zeros and calls the same decoder. The zero vector is the center of the standard normal prior. It gives a fixed prediction for a fixed observation and model.

```python
style = states.new_zeros((states.size(0), self.style_size))
return self.decode_actions(states, style)
```

`chunk_size=8` controls how many actions the model predicts. `action_steps=4` controls how many the simulator executes before calling the model again. At step $t$ the plan contains actions for $t$ through $t+7$. The simulator executes the predictions for $t$ through $t+3$, then uses the actual position $p_{t+4}$ to predict a fresh chunk for $t+4$ through $t+11$. The unused tail of the previous plan is discarded.

```python
state = torch.from_numpy(np.concatenate((position, goal))).unsqueeze(0)
actions = agent.predict(state)[0, :action_steps].numpy()
for action in actions:
    position = step(position, action)
    path.append(position.copy())
    if len(path) > MAX_STEPS or np.linalg.norm(goal - position) <= GOAL_RADIUS:
        break
```

`[0, :action_steps]` takes the only batch item and its first four predicted actions. The loop applies them one at a time and checks after each move. It can end partway through a chunk if the car reaches within $0.04$ of the goal or completes 24 moves.

Predicting eight steps lets the decoder learn a sequence of movements together. Executing four steps shares one forward pass across several moves while letting the next prediction start from the actual new position and correct earlier errors. This is **receding-horizon control**. Replanning every step would correct errors sooner and call the model more often. Executing all eight would make fewer calls and leave more time for errors to build up. The results below are for an execution length of four. [Inference](../run/agent.py#L79) · [Rollout loop](../../experiment.py#L72) · [Configuration](../run/configs.json)

<br>

## Run the experiment

Run these commands from the repository root.

```bash
python -m pip install -r Imitation-Learning/02.ACT/requirements.txt
python Imitation-Learning/02.ACT/main.py
```

The default CPU run trains for 20 epochs on 128 expert trajectories and uses 32 separate trajectories for validation. It evaluates the policy on another 32 start–goal pairs. A rollout succeeds if the agent gets within $0.04$ of the goal in up to 24 steps. [Configuration](../run/configs.json)

<br>

## Results

| Goals reached before training | Goals reached after training | Validation first-action MAE at epoch 20 | Mean final distance after training |
| ---: | ---: | ---: | ---: |
| 0/32 | 29/32 (90.6%) | 0.0689 | 0.0486 |

Validation uses $z=0$ and compares the first action in each chunk with the expert action, using the same metric as BC. During rollout, ACT executes up to four actions before predicting again. The right panel shows the first four evaluation paths, with shaded areas marking the goal radius. [Full metrics](../output/results.json)

| Loss curves and reaching trajectories |
| :---: |
| ![Training, validation, and reaching results](../output/training.png) |
