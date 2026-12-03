"""SAC 和 DDPG 共用的连续控制训练、评估和绘图流程。"""

import json
from pathlib import Path

import gymnasium as gym
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt


class ReplayBuffer:
    """按列存放本次训练的全部经验，随机抽取小批量。"""

    def __init__(self, capacity, observation_size, action_size, seed):
        widths = (observation_size, action_size, 1, observation_size, 1)
        self.columns = [np.empty((capacity, width), dtype=np.float32) for width in widths]
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def add(self, state, action, reward, next_state, terminated):
        for column, value in zip(self.columns, (state, action, reward, next_state, terminated)):
            column[self.size] = value
        self.size += 1

    def sample(self, batch_size):
        indices = self.rng.integers(self.size, size=batch_size)
        return tuple(torch.from_numpy(column[indices]) for column in self.columns)


def make_env(env_id):
    env = gym.make(env_id)
    if env_id == "MountainCarContinuous-v0":
        # 将位置和速度按环境边界缩放到同一范围，奖励和动力学仍由原环境计算。
        unit_bounds = np.ones_like(env.observation_space.high)
        env = gym.wrappers.RescaleObservation(env, -unit_bounds, unit_bounds)
    return env


def evaluate(agent, env, seeds):
    """每个种子评估一轮，使用确定性动作。"""
    returns = []
    lengths = []
    terminations = []
    for seed in seeds:
        state, _ = env.reset(seed=seed)
        episode_return = 0.0
        steps = 0
        while True:
            action = agent.act(state, explore=False)
            state, reward, terminated, truncated, _ = env.step(action)
            episode_return += float(reward)
            steps += 1
            if terminated or truncated:
                break
        returns.append(episode_return)
        lengths.append(steps)
        terminations.append(bool(terminated))
    return {"returns": returns, "lengths": lengths, "terminated": terminations,
            "mean": float(np.mean(returns)), "std": float(np.std(returns))}


def plot_results(results, path):
    history = results["training_returns"]
    episodes = np.arange(1, len(history) + 1)
    fig, (training, evaluation) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    training.plot(episodes, history, color="#91a7bd", linewidth=1, label="Episode return")
    window = min(10, len(history))
    rolling = np.convolve(history, np.ones(window) / window, mode="valid")
    training.plot(episodes[window - 1:], rolling, color="#155c8c", label=f"{window}-episode mean")
    training.set(xlabel="Training episode", ylabel="Return", title="Training with exploration")
    training.legend()

    for key, label, color in [("before", "Before training", "#697689"), ("after", "After training", "#087d69")]:
        values = results["evaluation"][key]["returns"]
        evaluation.scatter(range(1, len(values) + 1), values, s=22, alpha=0.8, label=label, color=color)
        evaluation.axhline(np.mean(values), linestyle="--", linewidth=1, color=color)
    evaluation.set(xlabel="Evaluation episode (same starts)", ylabel="Return", title="Deterministic evaluation")
    evaluation.legend()
    fig.suptitle(f'{results["algorithm"]} on {results["config"]["env_id"]}')
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_experiment(agent_class, project_dir: Path, env_id=None):
    config = json.loads((project_dir / "run" / "configs.json").read_text(encoding="utf-8"))
    if env_id is None:
        env_id = config["env_id"]
    overrides = config.pop("environments")[env_id]
    config.update(overrides, env_id=env_id)
    seed = config["seed"]
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    env = make_env(env_id)
    eval_env = make_env(env_id)
    eval_seeds = list(range(config["eval_seed"], config["eval_seed"] + config["eval_episodes"]))
    history = []
    training_lengths = []
    training_terminated = []
    updates = 0
    try:
        env.action_space.seed(seed)
        observation_size = env.observation_space.shape[0]
        agent = agent_class(observation_size, env.action_space.low, env.action_space.high, config)
        capacity = config["train_episodes"] * env.spec.max_episode_steps
        replay = ReplayBuffer(capacity, observation_size, env.action_space.shape[0], seed)
        before = evaluate(agent, eval_env, eval_seeds)
        for episode in range(1, config["train_episodes"] + 1):
            state, _ = env.reset(seed=seed + episode - 1)
            warmup = episode <= config["warmup_episodes"]
            episode_return = 0.0
            steps = 0
            while True:
                if warmup:
                    # 过山车连续推一段时间才容易积累动量；其余环境每步重新采样。
                    if steps % config.get("warmup_action_repeat", 1) == 0:
                        action = env.action_space.sample()
                else:
                    action = agent.act(state, explore=True)
                next_state, reward, terminated, truncated, _ = env.step(action)
                # 时间上限只结束本轮，算法仍可估计下一状态的价值。
                replay.add(state, action, reward, next_state, terminated)
                if not warmup and replay.size >= config["batch_size"]:
                    agent.update(replay.sample(config["batch_size"]))
                    updates += 1
                state = next_state
                episode_return += float(reward)
                steps += 1
                if terminated or truncated:
                    break
            history.append(episode_return)
            training_lengths.append(steps)
            training_terminated.append(bool(terminated))
            if episode % 10 == 0:
                print(f'Episode {episode}/{config["train_episodes"]}, last 10 mean {np.mean(history[-10:]):.1f}', flush=True)
        after = evaluate(agent, eval_env, eval_seeds)
    finally:
        env.close()
        eval_env.close()

    results = {
        "algorithm": project_dir.name.split(".", 1)[1], "config": config,
        "training_steps": replay.size, "gradient_updates": updates, "training_returns": history,
        "training_lengths": training_lengths, "training_terminated": training_terminated,
        "evaluation": {"seeds": eval_seeds, "before": before, "after": after},
    }
    output = project_dir / "output"
    if env_id != "Pendulum-v1":
        output = output / env_id
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot_results(results, output / "training.png")
    print(f'Deterministic evaluation: {before["mean"]:.2f} -> {after["mean"]:.2f}', flush=True)
