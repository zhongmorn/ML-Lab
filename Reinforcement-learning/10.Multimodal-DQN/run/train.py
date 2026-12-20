"""训练与配对评估共用一个网格环境。"""

import json
from collections import deque
from pathlib import Path
from random import Random

import numpy as np
import torch

from run.agent import Agent
from run.environment import ACTION_NAMES, VOCABULARY, GridWorld, sample_layout
from run.plot import plot_results


def evaluate(agent, env, layouts, mode="full"):
    successes, mistakes = 0, 0
    paired_successes = 0
    example_paths = []
    for index, layout in enumerate(layouts):
        pair = []
        for goal in (0, 1):
            observation = env.reset(layout, goal)
            # 文字对照把两种真实任务都呈现成同一条红色指令。
            red_tokens = observation[1].copy()
            red_tokens[-1] = VOCABULARY["red"]
            path = [env.position]

            for _ in range(env.max_steps):
                image, tokens = observation
                if mode == "no_image":
                    image = np.zeros_like(image)
                if mode == "fixed_text":
                    tokens = red_tokens
                observation, reward, terminated, truncated = env.step(agent.act((image, tokens)))
                path.append(env.position)
                if terminated or truncated:
                    break

            success = terminated and reward > 0
            pair.append(success)
            successes += success
            mistakes += terminated and reward < 0
            if index == 0:
                example_paths.append(path)
        paired_successes += all(pair)

    return {
        "successes": successes,
        "wrong_targets": mistakes,
        "timeouts": 2 * len(layouts) - successes - mistakes,
        "episodes": 2 * len(layouts),
        "both_instructions_succeeded": paired_successes,
    }, example_paths


def run_experiment():
    project = Path(__file__).resolve().parents[1]
    config = json.loads((project / "run/configs.json").read_text(encoding="utf-8"))
    seed = config["seed"]
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    layout_rng = np.random.default_rng(seed)
    eval_rng = np.random.default_rng(seed + 1)
    exploration = Random(seed)

    # 测试布局从训练采样中排除，同一布局配对测试红、蓝两条指令。
    held_out = {}
    while len(held_out) < config["eval_layouts"]:
        held_out[sample_layout(eval_rng)] = None
    layouts = list(held_out)
    env = GridWorld(config["max_steps"])
    agent = Agent(config)
    before, _ = evaluate(agent, env, layouts)
    replay = deque(maxlen=20000)
    history = []
    episodes = config["episodes"]
    batch_size = config["batch_size"]
    for episode in range(1, episodes + 1):
        layout = sample_layout(layout_rng)
        while layout in held_out:
            layout = sample_layout(layout_rng)
        image, tokens = env.reset(layout, exploration.randrange(2))
        epsilon = max(0.10, 1.0 - episode / (episodes * 0.65))
        episode_return = 0.0

        for _ in range(env.max_steps):
            if exploration.random() < epsilon:
                action = exploration.randrange(len(ACTION_NAMES))
            else:
                action = agent.act((image, tokens))
            (next_image, next_tokens), reward, terminated, truncated = env.step(action)
            replay.append((image, tokens, action, reward, next_image, next_tokens, terminated))
            if len(replay) >= max(batch_size, 256):
                samples = exploration.sample(replay, batch_size)
                batch = [torch.from_numpy(np.stack(column)) for column in zip(*samples)]
                batch[3] = batch[3].float()
                agent.update(batch)
            episode_return += reward
            image, tokens = next_image, next_tokens
            if terminated or truncated:
                break

        history.append({"return": round(episode_return, 5), "success": terminated and reward > 0})
        if episode % 200 == 0:
            rate = np.mean([row["success"] for row in history[-100:]])
            print(f"Episode {episode:4d} | recent success {rate:.0%} | epsilon {epsilon:.2f}", flush=True)

    full, paths = evaluate(agent, env, layouts)
    no_image, _ = evaluate(agent, env, layouts, "no_image")
    fixed_text, _ = evaluate(agent, env, layouts, "fixed_text")
    evaluations = {
        "before": before,
        "full": full,
        "no_image": no_image,
        "fixed_text": fixed_text,
    }
    results = {"config": config, "updates": agent.updates, "evaluation": evaluations, "history": history}
    output = project / "output"
    output.mkdir(exist_ok=True)
    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    plot_results(history, evaluations, layouts[0], paths, output / "training.png")
    for label, row in evaluations.items():
        print(f"{label}: {row['successes']}/{row['episodes']} reached the instructed target")
