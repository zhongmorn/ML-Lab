# DDPG
[中文](README.md) | English

Use continuous actions to swing up a pendulum, climb a hill, and balance a cart-mounted pole.

<br>

## Directory

```text
09.DDPG
├── main.py             # Start the experiment
├── requirements.txt    # Python dependencies
├── run
│   ├── agent.py        # Policy, critic, and updates
│   └── configs.json    # Training and evaluation settings
└── output              # Results and figure
```

Both continuous-control experiments use the same replay buffer, training loop, and evaluation procedure. [Shared training code](../../continuous_control.py)

<br>

## Three continuous-control tasks

| Environment | State $s$ | Action $a$ | Score and episode end |
| --- | --- | --- | --- |
| Swing-up · `Pendulum-v1` | Cosine $\cos\beta$ and sine $\sin\beta$ of the angle, and angular velocity $\dot\beta$ | Joint torque in $[-2,2]$ | Zero angle means upright. Angle, speed, and torque incur costs. Each episode lasts 200 steps. |
| Mountain car · `MountainCarContinuous-v0` | Position $x$ and velocity $v$ | Left or right motor command in $[-1,1]$ | Each action costs $0.1a^2$. Reaching the right summit adds 100. The default goal is $x\ge0.45$ with $v\ge0$. The limit is 999 steps. |
| Cart-mounted pole · `InvertedPendulum-v5` | Cart position, pole angle, cart velocity, pole angular velocity | Horizontal force on the cart in $[-3,3]$ | The pole starts nearly upright. Each healthy step earns 1. An absolute tilt above 0.2 radians or a nonfinite state ends the episode. The time limit is 1,000 steps. |

The pendulum angle $\beta$ is measured in radians from upright. Its cosine and sine together encode the direction of the rod. A dot means rate of change with time, so $\dot\beta$ gives the angle swept per second. The reward for the current torque $a$ is $r=-(\beta^2+0.1\dot\beta^2+0.001a^2)$. The angle is wrapped to $[-\pi,\pi]$, with half a turn in either direction at the endpoints. Squaring (superscript $2$) penalizes larger deviations, speeds, or torques in either direction.

The mountain car has a weak motor. Driving left first lets it pick up speed on the return trip and climb the right slope. The subscript $t$ counts environment steps. At this step the car has position $x_t$, velocity $v_t$, and motor command $a_t$. The index $t+1$ marks the next step. Away from position and speed limits, the environment updates velocity first and then position.

$$
v_{t+1}=v_t+0.0015a_t-0.0025\cos(3x_t),\qquad x_{t+1}=x_t+v_{t+1}.
$$

In the first equation, $0.0015a_t$ is the velocity change from the motor and $-0.0025\cos(3x_t)$ is the contribution from the slope at the current position. Pushing costs reward immediately, while the summit bonus can be many steps away. The cart-mounted pole earns feedback on each balanced step. The swing-up pendulum has to swing up, slow down, and balance. [Pendulum](https://gymnasium.farama.org/environments/classic_control/pendulum/) · [Continuous Mountain Car](https://gymnasium.farama.org/environments/classic_control/mountain_car_continuous/) · [MuJoCo Inverted Pendulum](https://gymnasium.farama.org/environments/mujoco/inverted_pendulum/)

<br>

## One DDPG update, from equations to code

**DDPG is an actor–critic algorithm with a deterministic actor.** The actor chooses an action and the critic evaluates it. In DDPG, $\mu_\theta(s)$ gives one action directly from state $s$ and the weights $\theta$ in `self.actor`. The critic $Q_\phi(s,a)$, with weights $\phi$ in `self.critic`, estimates the return from taking action $a$ and then following that policy.

A stochastic actor–critic such as A2C learns a distribution and samples an action during training. Its policy-gradient update weights the sampled action’s log probability by its **advantage**, an estimate of how much better or worse the outcome was than expected at that state. Positive advantage pushes the policy to favor that sampled action. DDPG gets its update direction by differentiating the critic’s score with respect to the actor’s output. [Deterministic Policy Gradient](https://proceedings.mlr.press/v32/silver14.html)

<br>

### 1. Build the actor and critic

For the mountain car, the actor reads two numbers, the scaled position and velocity, and predicts one raw motor command. `policy_action` converts that number into the action $\mu_\theta(s)$. The critic reads three numbers, the same position and velocity plus a proposed command $a$, and outputs one score $Q_\phi(s,a)$. Both networks have two hidden layers with 128 units and a ReLU activation after each hidden layer. The actor has widths $2\to128\to128\to1$ and the critic has widths $3\to128\to128\to1$. They learn separate weights. [Network layers](../run/agent.py#L11) · [Network construction](../run/agent.py#L47)

```python
self.actor = make_network(observation_size, config["hidden_size"], action_size)
self.critic = make_network(observation_size + action_size, config["hidden_size"], 1)
self.target_actor = deepcopy(self.actor).requires_grad_(False)
self.target_critic = deepcopy(self.critic).requires_grad_(False)
```

`target_actor` and `target_critic` start as independent copies of the two networks. They provide a slowly changing answer for the critic to learn from. A bar over $\bar\mu$ or $\bar Q$ identifies the corresponding target copy.

The critic predicts the discounted return $G_t$ starting with step $t$. Here $r_t$ is the reward earned on that step. The discount $\gamma$ (`self.gamma`) sets the value of future rewards today. With $\gamma=0.99$, one point on the next step counts as 0.99 points now. A point two steps later counts as $0.99^2$.

$$
G_t=r_t+\gamma r_{t+1}+\gamma^2r_{t+2}+\cdots,\qquad
Q^{\mu}(s,a)=\mathbb{E}_{\mu}\!\left[G_t\mid s_t=s,\ a_t=a\right].
$$

The superscript $\mu$ in $Q^\mu$ specifies the policy followed afterward. $\mathbb E_\mu$ averages the possible returns from following that policy. The vertical bar $\mid$ means “given.” The current state is $s_t=s$ and the first action is $a_t=a$. `Agent.update` uses one-step estimates to learn this expected value. In the plot, `episode_return` directly sums each `reward`. [Network update](../run/agent.py#L80) · [Evaluation code](../../continuous_control.py#L54)

<br>

### 2. Compute a deterministic action and collect experience

Each task has one scalar action. The raw output of the last actor layer is $z_\theta(s)$. The bounds $l$ and $h$ are the smallest and largest permitted commands. The function $\tanh$ smoothly squeezes any real input into $(-1,1)$. `policy_action` multiplies this value by the half-width $c$ and adds the midpoint $b$ to obtain a legal action.

$$
b=\frac{h+l}{2},\qquad c=\frac{h-l}{2},\qquad
\mu_\theta(s)=b+c\tanh z_\theta(s).
$$

```python
return self.center + self.scale * torch.tanh(policy(observations))
```

`policy(observations)` gives $z_\theta(s)$, `self.center` corresponds to $b$, and `self.scale` to $c$. When $\tanh z=0.5$, the mountain car gets a motor command of $0.5$ and the cart-mounted pole gets $1.5$. During exploration, `Agent.act` adds noise and clips the result, giving $a=\operatorname{clip}(\mu_\theta(s)+c\sigma\epsilon,l,h)$.

```python
action = self.policy_action(self.actor, state)
if explore:
    action = action + torch.randn_like(action) * self.scale * self.exploration_std
return action.clamp(self.low, self.high).numpy()
```

The notation $\epsilon\sim\mathcal N(0,1)$ means that `torch.randn_like(action)` draws a perturbation from a normal distribution of mean 0 and variance 1. The noise standard deviation in action units is the configuration value $\sigma$ (`exploration_std`) times the action half-width $c$. The final $\operatorname{clip}$ (`clamp`) moves an out-of-range command to the nearest boundary. Randomness enters only after the actor has produced its action. Evaluation uses `agent.act(state, explore=False)`, so repeating a state with unchanged weights gives the same command. [Actor output](../run/agent.py#L62) · [Evaluation](../../continuous_control.py#L53)

During warmup the loop uses `env.action_space.sample()` to choose random commands. After warmup it switches to `agent.act(state, explore=True)`. The action passed to `env.step(action)` is the one stored by `replay.add`. The update draws a random batch from these records. This lets the current actor learn from actions collected by an earlier actor with exploration noise, or by the warmup rule. [Training and replay](../../continuous_control.py#L118)

| Action inside `Agent.update` | Where it comes from | What uses it |
| --- | --- | --- |
| `actions` | The command actually executed at the recorded state, including any exploration | Online critic, to fit the recorded outcome |
| `next_actions` | Target actor’s deterministic command at the **next** state | Target critic, to estimate the rest of the return |
| `policy_actions` | Current actor’s deterministic command at the **recorded** state | Actor loss, to find how changing that command would affect its score |

<br>

### 3. Compute the Bellman target and train the critic

Replay stores one record per transition. The training loop samples $B$ records into a batch, and $i$ labels a row from 1 to $B$. Row $i$ is $(s_i,a_i,r_i,s'_i,d_i)$, drawn respectively from `states`, `actions`, `rewards`, `next_states`, and `terminated`. The prime denotes the state reached after the action. The flag $d_i$ is 1 at true termination and 0 otherwise. A bar marks a slowly updated target network. Here $\bar\mu$ is `target_actor` and $\bar Q$ is `target_critic`. Together they produce $y_i$, the score the critic should learn for row $i$.

$$
y_i=r_i+\gamma(1-d_i)\bar Q\bigl(s'_i,\bar\mu(s'_i)\bigr).
$$

```python
with torch.no_grad():
    next_actions = self.policy_action(self.target_actor, next_states)
    next_q = self.target_critic(torch.cat((next_states, next_actions), dim=-1))
    target = rewards + self.gamma * (1 - terminated) * next_q
```

The target actor also gives one definite action for each next state. `policy_action(self.target_actor, next_states)` calls the actor directly, so exploration noise never enters `next_actions`. `rewards` contains the $r_i$, `next_q` scores each target action, and `target` contains the $y_i$. `torch.cat(..., dim=-1)` appends the corresponding action to each state row. For 128 mountain-car transitions, `next_states` has shape `(128, 2)` and `next_actions` has shape `(128, 1)`. The critic reads `(128, 3)` and returns one score per row. `torch.no_grad()` holds these answers fixed during backpropagation. Reaching the summit or toppling the pole sets $d_i=1$, so $y_i=r_i$. A time-limit truncation leaves $d_i=0$ and retains the next-state estimate.

The online critic computes $Q_\phi(s_i,a_i)$ for the action actually taken. Subtracting the target gives the error for one row. The notation $\sum_{i=1}^{B}$ adds the terms for rows 1 through $B$. Squaring the errors and dividing their sum by $B$ gives the critic loss $L_Q$, the mean squared error (MSE).

$$
L_Q=\frac{1}{B}\sum_{i=1}^{B}\bigl(Q_\phi(s_i,a_i)-y_i\bigr)^2.
$$

```python
q = self.critic(torch.cat((states, actions), dim=-1))
critic_loss = nn.functional.mse_loss(q, target)
self.critic_optimizer.zero_grad()
critic_loss.backward()
self.critic_optimizer.step()
```

Both `q` and `target` have shape `(128, 1)`, one score per row. `mse_loss` computes $L_Q$ and stores it in `critic_loss`. `zero_grad()` clears the old gradients. `backward()` calculates how a small change to each critic weight affects the loss, and `step()` uses Adam to adjust the critic parameters $\phi$. [Target calculation](../run/agent.py#L84) · [Critic update](../run/agent.py#L92)

<br>

### 4. Train the actor using the deterministic policy gradient

For the same batch of states, the current actor generates fresh `policy_actions`. A higher mean score is better. The actor’s loss $L_\mu$ (`actor_loss`) is the negative of that mean, which lets the optimizer minimize the loss.

$$
L_\mu=-\frac{1}{B}\sum_{i=1}^{B}Q_\phi\bigl(s_i,\mu_\theta(s_i)\bigr).
$$

Each action has a single component. The partial derivative $\partial Q/\partial a$ is the local rate at which the score changes with the action, holding the state and critic fixed. The vertical bar with $a=\mu_\theta(s_i)$ underneath means to evaluate this slope at the action the actor currently chooses. The operator $\nabla_\theta$ collects one derivative per actor parameter into a gradient. The chain rule multiplies how a parameter changes the action by how the action changes the score.

$$
\nabla_\theta L_\mu=-\frac{1}{B}\sum_{i=1}^{B}
\left.\frac{\partial Q_\phi(s_i,a)}{\partial a}\right|_{a=\mu_\theta(s_i)}
\nabla_\theta\mu_\theta(s_i).
$$

```python
self.critic.requires_grad_(False)
policy_actions = self.policy_action(self.actor, states)
actor_loss = -self.critic(torch.cat((states, policy_actions), dim=-1)).mean()
self.actor_optimizer.zero_grad()
actor_loss.backward()
self.actor_optimizer.step()
self.critic.requires_grad_(True)
```

`.mean()` averages the 128 scores. On `actor_loss.backward()`, PyTorch first differentiates the critic with respect to `policy_actions` to obtain the score’s slope at each chosen action (and applies the negative batch average). It then differentiates `policy_action(self.actor, states)` with respect to $\theta$ to send that signal to the actor’s weights. The critic’s weights stay fixed throughout this step. `actor_optimizer.step()` applies the resulting gradient. [Actor update](../run/agent.py#L103)

<br>

### 5. Move the target networks toward the updated networks

Once both optimizer steps finish, `self.soft_update(self.target_actor, self.actor)` and `self.soft_update(self.target_critic, self.critic)` move each target weight $\bar w$ toward its current online counterpart $w$. The fraction of the gap covered in one update is $\tau$, and the arrow $\leftarrow$ assigns the new value to the weight on its left. [Both updates](../run/agent.py#L118)

$$
\bar w\leftarrow(1-\tau)\bar w+\tau w,\qquad \tau=0.005.
$$

```python
for target_param, online_param in zip(target.parameters(), online.parameters()):
    target_param.lerp_(online_param, self.tau)
```

`lerp_` updates `target_param` in place by adding `self.tau` times the difference between the online and target weights. The actor and critic each use this rule. If a target weight is 4 and its online weight is 6, the updated target weight is 4.01. [Agent code](../run/agent.py) · [Deterministic Policy Gradient](https://proceedings.mlr.press/v32/silver14.html) · [DDPG paper](https://arxiv.org/abs/1509.02971)

<br>

### 6. Follow one mountain-car action through the update

Consider one hypothetical transition ($B=1$) below the goal. At this position and speed the actor returns $0.40$. Suppose exploration adds $0.05$. The car executes $0.45$, which becomes `actions` in replay. The reward is $r=-0.1(0.45)^2=-0.02025$ and the termination flag is $d=0$.

Suppose the target actor chooses $0.30$ in the next state (`next_actions`). Its target critic gives that action a score of $8$ (`next_q`). In the recorded state the online critic gives the executed action $0.45$ a score of $7$ (`q`). With $\gamma=0.99$ the critic computes

$$
y=-0.02025+0.99\times8=7.89975,\qquad L_Q=(7-7.89975)^2\approx0.80955.
$$

Now the online actor sees the recorded state again. Suppose it still chooses $0.40$ (`policy_actions`), and the updated critic’s slope there is $\partial Q/\partial a=2$. For the car, $a=\tanh z$ and the slope of this function at the actor’s raw output $z$ is $1-a^2=1-0.40^2=0.84$. For this single sample, `actor_loss.backward()` therefore passes $\partial L_\mu/\partial z=-2\times0.84=-1.68$ back through the actor. This gradient favors a stronger push to the right. The code evaluated the slope at the actor’s own $0.40$, even though the car had executed $0.45$.

**One measured update on the swing-up pendulum.** With fresh weights initialized using seed 42 and the state fixed at `[1, 0, 0]`, three calls with `explore=False` all gave the same torque, $0.00310111$. With exploration on, the first torque actually sent to the environment was $-0.09049073$ (`actions`). On that one transition, the target actor chose $0.00310725$ at the next state (`next_actions`). The current actor still chose $0.00310111$ at the original state (`policy_actions`). During `Agent.update`, the critic’s slope at this current action was $\partial Q/\partial a=+0.00011168$. After a single Adam update of the actor, the same original state gave a new deterministic torque of $0.07820382$. This diagnostic uses a batch of one to show where each number enters the update.

<br>

## Run

From the repository root, run one command per task to train separate networks.

```bash
cd Reinforcement-learning/09.DDPG
python -m pip install -r requirements.txt
python main.py
python main.py MountainCarContinuous-v0
python main.py InvertedPendulum-v5
```

`python main.py` uses the default `env_id`, `Pendulum-v1`. Shared parameters live in `run/configs.json`. Entries under `environments` override the common settings for a particular task. Training starts by collecting random actions. After warmup, each environment step triggers an update round when replay holds at least 128 transitions. Each round samples 128 transitions and takes one optimizer step for the actor and one for the critic. [Configuration](../run/configs.json) · [Training loop](../../continuous_control.py)

| Environment | Training episodes | Random warmup | Hidden layer widths / exploration noise $\sigma$ | Inputs and actions |
| --- | ---: | ---: | --- | --- |
| Swing-up pendulum | 100 | 5 episodes | 128, 128 / 0.15 | Raw observations, fresh random action at every warmup step |
| Mountain car | 100 | 10 episodes | 128, 128 / 0.15 | Position and velocity scaled separately to $[-1,1]$ using the environment bounds. Each random warmup command lasts up to 40 steps so the car can build momentum |
| Cart-mounted pole | 400 | 100 episodes | 16, 16 / 0.25 | Raw observations, fresh random action at every warmup step |

Each task uses one CPU thread, training seed 42, and Adam with a fixed learning rate of 0.003. The discount is $\gamma=0.99$ and the target update rate is $\tau=0.005$. Training and evaluation use the original environment rewards. For the cart-mounted pole the exploration noise has a standard deviation of $3\times0.25=0.75$ in action units. Before and after training, the deterministic policy is evaluated on the same 30 held-out starts (reset seeds 30000–30029).

<br>

## Results

The tables report mean return ± SD. The first number is the average score over the 30 evaluation starts. SD (standard deviation) describes how spread out those scores are.

| Task and episode data | Mean return ± SD before training | Mean return ± SD after training | Training steps | Update rounds |
| --- | ---: | ---: | ---: | ---: |
| [Swing-up pendulum](../output/results.json) | -1171.64 ± 335.90 | -132.87 ± 76.26 | 20,000 | 19,000 |
| [Mountain car](../output/MountainCarContinuous-v0/results.json) | -0.000374 ± 0.000003 | 92.15 ± 0.17 | 18,688 | 14,206 |
| [Cart-mounted pole](../output/InvertedPendulum-v5/results.json) | 25.20 ± 4.45 | 32.33 ± 0.47 | 7,487 | 6,891 |

- The swing-up pendulum improved at all 30 starts. Zero is the best possible episode return on this task.
- Mountain-car goal completions rose from **0/30** to **30/30**. The initial policy barely moved the motor, so it spent little effort and missed the summit. The final policy reached the goal in 78.87 steps on average.
- Mean episode length for the cart-mounted pole changed from **26.20** to **33.33** steps. At both evaluations, **0/30** runs balanced to the 1,000-step limit. The terminal fall earns zero, so episode length can exceed return by one.

An earlier cart-mounted pole run used 200 episodes, hidden layers of width 128 and an exploration noise coefficient of 0.15. Five random warmup episodes collected just 29 transitions. Each of the final 20 training episodes returned 2. The final configuration extends warmup and training, reduces network width, and increases exploration noise in response to this training curve. Its results reflect the combined changes.

In each figure, the left panel shows exploration returns and their 10-episode moving mean. The right panel pairs the initial and final returns from each evaluation start. The reported standard deviations describe variation across these 30 starts.

| Swing-up pendulum | Mountain car | Cart-mounted pole |
| :---: | :---: | :---: |
| [![Pendulum training and evaluation](../output/training.png)](../output/training.png) | [![Mountain-car training and evaluation](../output/MountainCarContinuous-v0/training.png)](../output/MountainCarContinuous-v0/training.png) | [![Cart-mounted pole training and evaluation](../output/InvertedPendulum-v5/training.png)](../output/InvertedPendulum-v5/training.png) |
