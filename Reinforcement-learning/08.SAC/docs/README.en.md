# SAC · Continuous Control
[中文](README.md) | English

Soft Actor-Critic (SAC) learns a separate policy for each of three environments. At each step, the policy selects the direction and magnitude of a force or torque. Two Q networks estimate how that choice affects future return.

<br>

## Directory

```text
08.SAC
├── main.py             # Experiment entry point
├── requirements.txt    # Dependencies
├── run
│   ├── agent.py        # Stochastic policy, twin critics, and updates
│   └── configs.json    # Environment, training, and evaluation settings
└── output              # Episode records and plots for each task
```

SAC and DDPG share the environment loop, replay buffer, evaluation, and plotting code. [Training code](../../continuous_control.py)

<br>

## What each environment rewards

$s$ is the current observation, $a$ is the action sent to the environment, and $r$ is the reward for that step. The training loop calls these `state`, `action`, and `reward`. An interval such as $a\in[-2,2]$ gives the allowed action range.

| Environment and task | Observation | Action | Environment reward |
| --- | --- | --- | --- |
| [Pendulum-v1](https://gymnasium.farama.org/environments/classic_control/pendulum/) · swing the pendulum upright | Cosine and sine of angle, angular velocity | Joint torque $a\in[-2,2]$ | Penalizes deviation from upright, angular speed, and torque at each step. An episode lasts 200 steps. |
| [MountainCarContinuous-v0](https://gymnasium.farama.org/environments/classic_control/mountain_car_continuous/) · reach the right hilltop | Car position $x$ and velocity $v$ | Throttle $a\in[-1,1]$ | Each action costs $0.1a^2$. Reaching the goal earns another 100 points. The time limit is 999 steps. |
| [InvertedPendulum-v5](https://gymnasium.farama.org/environments/mujoco/inverted_pendulum/) · balance a pole on a moving cart | Cart position, pole angle, cart velocity, pole angular velocity | Horizontal cart force $a\in[-3,3]$ | Each healthy step earns 1. Tilting beyond 0.2 radians ends the episode. The time limit is 1,000 steps. |

Pendulum uses $r=-\left(\theta^2+0.1\dot\theta^2+0.001a^2\right)$, where $\theta$ is the angle from upright, wrapped to $[-\pi,\pi]$ radians, with $\pi$ the circle constant. The dot in $\dot\theta$ denotes angular velocity, the change in angle per second. A return closer to zero means smaller total penalties. InvertedPendulum starts close to upright and awards 1 for each healthy step. If the pole falls on step $T$, that step earns zero and the return is $T-1$. Staying healthy to the time limit earns 1,000.

MountainCar requires momentum. The subscript $t$ labels the current step and $t+1$ the next. At step $t$, $x_t$ is position, $v_t$ is velocity, and $a_t$ is throttle. Away from the speed and position limits, the environment updates velocity first, then uses the new velocity to update position.

$$
v_{t+1}=v_t+0.0015a_t-0.0025\cos(3x_t),\qquad x_{t+1}=x_t+v_{t+1}.
$$

At $x_t=-0.2$, even full right throttle gives a velocity change of $0.0015-0.0025\cos(-0.6)\approx-0.00056$. The car needs speed accumulated earlier to clear this part of the slope. A car that stays in the valley and spends little energy can earn a return near zero. The results therefore also report how often the policy reached the goal.

<br>

## How SAC learns

### 1. Sample a bounded action

For a state $s$, `Actor.forward` outputs a Gaussian mean $\mu_\phi(s)$ and log standard deviation $\ell_\phi(s)$, where the subscript $\phi$ denotes the current policy weights and $s$ is the input. The mean $\mu_\phi(s)$ is `mean`, the center of the draws. The log standard deviation $\ell_\phi(s)$ is `log_std`. The code clamps it to $[-5,2]$ and takes the exponential $\sigma=e^\ell$ (`log_std.exp()`) to recover the standard deviation. Larger $\sigma$ typically produces draws farther from the center.

$u$ is the **action before squashing**, called `raw` in the code. In $\varepsilon\sim\mathcal N(0,1)$, the symbol $\sim$ means “drawn from.” The noise $\varepsilon$ (`noise`) is one draw from a normal distribution with mean 0 and standard deviation 1. Given state $s$, the policy draws $u$ from a Gaussian distribution, so it can take any real value. The function $\tanh$ squeezes that draw into $(-1,1)$. Multiplying by the action interval’s half-width $c$ (`scale`) and adding its midpoint $b$ (`center`) gives the action $a$ sent to the environment.

For example, suppose the Pendulum policy gives mean $\mu=0$ and standard deviation $\sigma=1$, and the noise draw is $\varepsilon=0.5$. Then $u=0+1\times0.5=0.5$. Pendulum accepts torques in $[-2,2]$, so the torque it receives is $a=2\tanh(0.5)\approx0.9242$.

$$
\varepsilon\sim\mathcal N(0,1),\qquad
u=\mu_\phi(s)+\sigma_\phi(s)\varepsilon,\qquad
a=b+c\tanh u .
$$

```python
mean, log_std = self(observations)
noise = torch.randn_like(mean)
raw = mean + log_std.exp() * noise
```

`noise` is $\varepsilon$ and `log_std.exp()` is $\sigma$. The third line computes `raw`, the value of $u$ for this draw.

```python
return self.center + self.scale * raw.tanh()
```

For Pendulum, `center` is 0 and `scale` is 2. For a given noise draw, `raw` still depends on `mean` and `log_std`. This **reparameterization** lets gradients travel through the sampled action to the policy. Evaluation passes `mean` directly to `squash`. [`squash`](../run/agent.py#L52) · [`sample`](../run/agent.py#L57) · [`act`](../run/agent.py#L103)

<br>

### 2. Account for the change in probability density

$\pi_\phi$ is the policy with weights $\phi$. Its value $\pi_\phi(a\mid s)$ is the probability density at action $a$ given state $s$. The bar $\mid$ means “given.” Replacing $a$ with a dot, as in $\pi_\phi(\cdot\mid s)$, refers to the whole action distribution at that state.

Entropy $\mathcal H$ measures how spread out that distribution is. To read $\mathcal H(\pi_\phi(\cdot\mid s))=-\mathbb E_{a\sim\pi_\phi(\cdot\mid s)}[\log\pi_\phi(a\mid s)]$, hold the state fixed, draw actions from the policy, and average their negative log densities. $\mathbb E$ denotes this expectation, $\log$ is the natural logarithm, and `log_prob` is the log density for one draw. Squashing a Gaussian sample with $\tanh$ compresses intervals near the action limits. The same probability mass in a narrower interval has a different density.

For these one-dimensional actions, the derivative of the transformation is $\mathrm da/\mathrm du=c(1-\tanh^2u)$. This derivative tells how much $a$ changes for a small change in $u$. In the Gaussian term below, $\pi$ in $2\pi$ is the circle constant (`math.pi`), while $\pi_\phi(a\mid s)$ denotes the policy density.

$$
\log\pi_\phi(a\mid s)=
\underbrace{-\tfrac12(\varepsilon^2+\log(2\pi))-\log\sigma}_{\text{Gaussian log density}}
-\log c-\log(1-\tanh^2u).
$$

```python
log_prob = -0.5 * (noise.square() + math.log(2 * math.pi)) - log_std
log_tanh_derivative = 2 * (math.log(2) - raw - F.softplus(-2 * raw))
log_prob = log_prob - log_tanh_derivative - self.scale.log()
return self.squash(raw), log_prob.sum(dim=-1, keepdim=True)
```

The first line computes the Gaussian log density. The third subtracts the two correction terms. The final line returns the action and its log density. For 128 transitions, `keepdim=True` keeps `log_prob` shaped `(128, 1)`, one value per transition.

The code computes $\log(1-\tanh^2 u)$ as `log_tanh_derivative` for stability near $\tanh u=\pm1$. The temperature $\alpha$ (`self.alpha`) weights the entropy term and is fixed at 0.2. A higher value encourages a broader policy.

A trajectory is a sequence of steps under the policy. Training aims to maximize $J(\phi)$, the objective for the current policy weights. At step $t$ the agent observes $s_t$, takes $a_t$, earns $r_t$, and adds the exploration term $-\alpha\log\pi_\phi(a_t\mid s_t)$.

The sum $\sum_{t\ge0}$ combines the steps, and $\gamma^t$ gives later steps less weight. Here $\gamma=0.99$ (`self.gamma`), so one point a step later counts as 0.99 points now. The outer $\mathbb E_{\pi_\phi}$ averages over possible trajectories under this policy. Evaluation returns sum the environment rewards.

$$
J(\phi)=\mathbb E_{\pi_\phi}\!\left[\sum_{t\ge0}\gamma^t\big(r_t-\alpha\log\pi_\phi(a_t\mid s_t)\big)\right].
$$

The training loop stores the `reward` returned by `env.step(action)` in replay. The `target` and `actor_loss` below turn this long-horizon objective into updates on minibatches. [Training loop](../../continuous_control.py)

<br>

### 3. Fit two critics to the same target

The training loop samples past transitions $(s,a,r,s',d)$ from replay and passes them to `Agent.update`. Here $r$ is the one-step training reward in replay and $d=1$ denotes a true terminal transition. A prime (′) marks the next step. $s'$ is the observation after the recorded action (`next_states`), and $a'$ is a fresh policy action there (`next_actions`).

$Q_i(s,a)$ is critic $i$’s estimate of the discounted return for taking that action and then following the policy, including future entropy bonuses. The overbar in $\bar Q_i$ denotes its slowly updated target copy. $\min_{i=1,2}$ selects the lower score from those two copies (`self.targets[0]` and `self.targets[1]`) to compute the training target $y$ (`target`) for this transition.

$$
y=r+\gamma(1-d)\big[\min_{i=1,2}\bar Q_i(s',a')
                      -\alpha\log\pi_\phi(a'\mid s')\big].
$$

```python
states, actions, rewards, next_states, terminated = batch
with torch.no_grad():
    next_actions, next_log_prob = self.actor.sample(next_states)
    next_inputs = torch.cat((next_states, next_actions), dim=-1)
    next_q = torch.minimum(self.targets[0](next_inputs), self.targets[1](next_inputs))
    target = rewards + self.gamma * (1 - terminated) * (next_q - self.alpha * next_log_prob)
```

`states` and `actions` record what the agent actually did. The target looks one step ahead, so `sample` reads `next_states`. `next_inputs` joins each next state to its newly sampled action so both target critics score the same pair. `next_q` is the lower score and `next_log_prob` is that action’s log density. Each transition gets its own `target`.

Taking the smaller estimate helps limit overestimation. Reaching the hilltop or losing pole balance sets $d=1$, so the target is just $r$. At a time limit the loop resets the environment, but the transition keeps $d=0$ and includes the next-state estimate.

$L_Q$ is the critic loss (`critic_loss`), which measures how far the scores are from their targets. A batch holds $B=128$ transitions here. Subscript $j$ indexes a transition, $s_j,a_j$ are its recorded state and action, and $y_j$ is its target. The inner sum adds the squared errors of the two critics. The outer sum and division by $B$ average over transitions.

$$
L_Q=\frac{1}{B}\sum_{j=1}^B\sum_{i=1}^2\big(Q_i(s_j,a_j)-y_j\big)^2 .
$$

```python
inputs = torch.cat((states, actions), dim=-1)
critic_loss = F.mse_loss(self.critics[0](inputs), target) + F.mse_loss(self.critics[1](inputs), target)
self.critic_optimizer.zero_grad()
critic_loss.backward()
self.critic_optimizer.step()
```

Here the inputs use the recorded `actions` again. Each `F.mse_loss` averages one critic’s squared errors over the batch. `no_grad()` kept the target fixed. `backward()` computes gradients for the two online critics and `critic_optimizer.step()` updates their weights. [`update`](../run/agent.py#L114)

<br>

### 4. Improve the policy and update the targets

$L_\pi$ is the policy loss (`actor_loss`). In this formula, each state $s_j$ gets a fresh noise draw $\varepsilon_j$ and hence a new action $a_j^{\mathrm{new}}$ (`policy_actions`). A higher score lowers the loss, while the entropy term encourages exploration.

$$
L_\pi=\frac1B\sum_{j=1}^B
\left[\alpha\log\pi_\phi(a_j^{\mathrm{new}}\mid s_j)-\min_i Q_i(s_j,a_j^{\mathrm{new}})\right],
\qquad a_j^{\mathrm{new}}=b+c\tanh\big(\mu_\phi(s_j)+\sigma_\phi(s_j)\varepsilon_j\big).
$$

```python
self.critics.requires_grad_(False)
policy_actions, log_prob = self.actor.sample(states)
policy_inputs = torch.cat((states, policy_actions), dim=-1)
policy_q = torch.minimum(self.critics[0](policy_inputs), self.critics[1](policy_inputs))
actor_loss = (self.alpha * log_prob - policy_q).mean()
self.actor_optimizer.zero_grad()
actor_loss.backward()
self.actor_optimizer.step()
```

`policy_actions` are fresh actions for `states`. `policy_q` is their lower critic score, and `log_prob` comes from the same draw. `.mean()` takes the batch average in the formula. `actor_loss.backward()` follows the path from `policy_q` through `policy_actions` to the actor and also differentiates the log-density term. `actor_optimizer.step()` then updates the policy.

`requires_grad_(False)` freezes the critic weights while keeping the score differentiable with respect to the action. After the update, each target moves toward its matching online critic, whose parameters are $\psi_i$ (`online_param`). The target parameters are $\bar\psi_i$ (`target_param`). The arrow $\leftarrow$ means to write the value on the right back into the target. With update fraction $\tau=0.005$ (`self.tau`), the target closes 0.5% of the remaining gap.

$$
\bar\psi_i\leftarrow(1-\tau)\bar\psi_i+\tau\psi_i,\qquad i=1,2 .
$$

```python
target_param.lerp_(online_param, self.tau)
```

For a target weight of 4 and an online weight of 6, `lerp_` sets the target to $4+0.005(6-4)=4.01$. This runs on each parameter of both target critics.

[Algorithm code](../run/agent.py) · [Original SAC paper](https://proceedings.mlr.press/v80/haarnoja18b.html) · [Twin target critics](https://arxiv.org/abs/1812.05905)

<br>

### 5. Work through one Pendulum transition

Suppose the step earns $r=-1$ and the episode continues. At the next state the policy gives $\mu=0,\sigma=1$ and draws $\varepsilon=0.5$. The following values illustrate one update.

| Code | Substitution | Result |
| --- | --- | ---: |
| `Actor.sample` | $u=0+1\times0.5$, then $a'=2\tanh(0.5)$ | $a'\approx0.9242$ |
| `next_log_prob` | Start with Gaussian log density $-1.0439$ and subtract $\log[2(1-\tanh^2(0.5))]$ | $-1.4969$ |
| `target` | Suppose the target Q values are $-3,-2$. With $\gamma=0.99,\alpha=0.2$, compute $-1+0.99[-3-0.2(-1.4969)]$ | $y\approx-3.6736$ |
| `critic_loss` | Suppose the current estimates are $-3.5,-3$. Add their squared errors against $y$. | $0.4839$ |

Both online estimates exceed the target. This sample's gradient pushes the fitted values down. An actual update averages over a minibatch.

<br>

## Run the experiments

From the repository root, enter the SAC folder and install its dependencies, including MuJoCo for InvertedPendulum. Each of the last three commands starts an independent training run.

```bash
cd Reinforcement-learning/08.SAC
python -m pip install -r requirements.txt
python main.py
python main.py MountainCarContinuous-v0
python main.py InvertedPendulum-v5
```

In `run/configs.json`, `env_id` selects the default task, currently `Pendulum-v1`. A command-line environment name applies to that run. The `environments` entries supply per-task settings. [Configuration](../run/configs.json)

| Environment | Training episodes | Warm-up actions |
| --- | ---: | --- |
| Pendulum-v1 | 100 | Draw a uniform action at each step for 5 episodes. |
| MountainCarContinuous-v0 | 100 | For the first 10 episodes, draw a uniform throttle and hold it for up to 40 steps. The policy then chooses an action at every step. |
| InvertedPendulum-v5 | 200 | Draw a uniform action at each step for 5 episodes. |

MountainCar position and velocity have different scales. In both training and evaluation, their declared bounds give the network inputs $\tilde x=(x+0.3)/0.9,\;\tilde v=v/0.07$. The tildes mark the rescaled values $\tilde x,\tilde v$ that the network reads. All three tasks use the original environment rewards.

Each run uses one CPU thread and training seed 42. Once warm-up is complete and replay holds at least 128 transitions, each environment step triggers one update on 128 uniformly sampled transitions. The networks use two hidden layers of 128 units each. Adam uses a fixed learning rate of 0.003, with $\gamma=0.99$, $\tau=0.005$, and $\alpha=0.2$. The deterministic policy is evaluated before and after training on the same 30 initial states under seeds 30000–30029.

<br>

## Results

In “mean ± SD,” the first number is the average return at the 30 starts. The second is the standard deviation of those 30 scores, a measure of how much they vary. One update round includes one joint critic optimizer step and one policy optimizer step. The environment links open the episode records.

| Environment | Training episodes | Environment steps / update rounds | Before training, mean return ± SD | After training, mean return ± SD |
| --- | ---: | ---: | ---: | ---: |
| [Pendulum-v1](../output/results.json) | 100 | 20,000 / 19,000 | -1315.32 ± 164.89 | -130.36 ± 75.11 |
| [MountainCarContinuous-v0](../output/MountainCarContinuous-v0/results.json) | 100 | 21,634 / 17,152 | -0.50 ± 0.02 | 94.53 ± 0.26 |
| [InvertedPendulum-v5](../output/InvertedPendulum-v5/results.json) | 200 | 72,198 / 72,071 | 13.20 ± 0.75 | 36.37 ± 0.55 |

- **Pendulum.** The trained policy earned a higher return at all 30 initial states. Mean return improved from −1315.32 to −130.36.
- **MountainCar.** All 30 initial evaluations timed out at 999 steps. During warm-up, 9 of the 10 episodes reached the goal, giving replay examples of the goal bonus. The final policy reached the goal at all 30 starts, taking 71.90 steps on average.
- **InvertedPendulum.** Mean episode length increased from 14.20 to 37.37 steps. Mean training return reached 1,000 across episodes 131–140 and fell to 42.1 across episodes 191–200. During evaluation the final policy lost balance at all 30 starts. It completed 0/30 episodes at the 1,000-step limit.

The left panel of each figure shows training returns and their 10-episode moving mean. The right panel compares the policies before and after training at matched initial states. Click a figure to enlarge it.

| Pendulum | MountainCar | InvertedPendulum |
| :---: | :---: | :---: |
| [![Pendulum training and evaluation](../output/training.png)](../output/training.png) | [![MountainCar training and evaluation](../output/MountainCarContinuous-v0/training.png)](../output/MountainCarContinuous-v0/training.png) | [![InvertedPendulum training and evaluation](../output/InvertedPendulum-v5/training.png)](../output/InvertedPendulum-v5/training.png) |
