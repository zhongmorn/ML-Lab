# BC (Behavior Cloning)
[中文](README.md) | English

Train a point agent to reach a goal in a 2D workspace by copying a scripted expert.

<br>

## Directory

```text
01.BC
├── main.py             # Experiment entry point
├── requirements.txt    # Python dependencies
├── run
│   ├── agent.py        # Action prediction and loss
│   └── configs.json    # Training settings
└── output              # Experiment results
```

BC and ACT use the same environment, expert, and evaluation procedure. [Shared experiment code](../../experiment.py)

<br>

## Observations, actions, and demonstrations

The observation $o=(x,y,g_x,g_y)$ contains the current position $p=(x,y)$ and goal $g=(g_x,g_y)$. The action $a=(a_x,a_y)$ has two components in $[-1,1]$. The environment multiplies them by $0.15$ to get the displacement and keeps the new position within the workspace.

The expert chooses $a^*=\operatorname{clip}((g-p)/0.15,-1,1)$. Clipping applies separately to each component. Far from the goal, the expert can use the largest step. Close to the goal, it takes the smaller step needed to reach it. A demonstration records an observation and the expert action $(o,a^*)$ at every step.

<br>

## How the policy learns

A fully connected network with two ReLU hidden layers takes four numbers and returns two. The final $\tanh$ maps the outputs into the action range. For a predicted action $\hat a$ and expert action $a^*$, the sample loss is the mean absolute error across both components.

$$
\hat a=\tanh(f_\theta(o)),\qquad
L=\frac{|\hat a_x-a_x^*|+|\hat a_y-a_y^*|}{2}.
$$

$f_\theta$ is the network before the final `tanh` and $\theta$ denotes its parameters. `self.policy(states)` gives $\hat a$ and `actions[:, 0]` selects the first demonstrated action $a^*$ for each sample. `l1_loss` averages the errors across a batch.

```python
return nn.functional.l1_loss(self.policy(states), actions[:, 0])
```

During a rollout, `predict` reads the new observation after every step and predicts the next action. [Policy code](../run/agent.py) · [Action chunks in ACT](../../02.ACT/docs/README.en.md)

<br>

## Run the experiment

Run these commands from the repository root.

```bash
python -m pip install -r Imitation-Learning/01.BC/requirements.txt
python Imitation-Learning/01.BC/main.py
```

The default CPU run trains for 20 epochs on 128 expert trajectories and uses another 32 for validation. The policy then drives the agent from 32 independent start–goal pairs. A rollout succeeds if the agent gets within $0.04$ of the goal in up to 24 steps. [Configuration](../run/configs.json)

<br>

## Results

| Goals reached before training | Goals reached after training | Validation first-action MAE at epoch 20 | Mean final distance after training |
| ---: | ---: | ---: | ---: |
| 0/32 | 23/32 (71.9%) | 0.1344 | 0.0417 |

Validation first-action MAE measures one-step prediction error on held-out expert observations. During rollout, BC predicts again after every step. The right panel shows the first four evaluation paths, with shaded areas marking the goal radius. [Full metrics](../output/results.json)

| Loss curves and reaching trajectories |
| :---: |
| ![Training, validation, and reaching results](../output/training.png) |
