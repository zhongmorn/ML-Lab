"""BC 和 ACT 共用的小车到点任务、示范数据与评估流程。"""

import json

import matplotlib
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Circle


STEP_SIZE = 0.15
GOAL_RADIUS = 0.04
MAX_STEPS = 24
TRAIN_EPISODES = 128
VALIDATION_EPISODES = 32
EVALUATION_EPISODES = 32


def sample_tasks(count, seed):
    """生成小车与目标的初始坐标，每行是 [x, y, gx, gy]。"""
    rng = np.random.default_rng(seed)
    return rng.uniform(-0.85, 0.85, size=(count, 4)).astype(np.float32)


def step(position, action):
    """把归一化动作变成实际位移，将小车留在场地内。"""
    return np.clip(position + STEP_SIZE * action, -1.0, 1.0)


def demonstrations(tasks, chunk_size):
    observations, targets, masks = [], [], []
    for task in tasks:
        position, goal = task[:2], task[2:]
        states, actions = [], []

        # 专家朝着目标走，距离很近时缩短步幅以免越过目标。
        for _ in range(MAX_STEPS):
            action = np.clip((goal - position) / STEP_SIZE, -1.0, 1.0)
            states.append(np.concatenate((position, goal)))
            actions.append(action)
            position = step(position, action)
            if np.linalg.norm(goal - position) <= GOAL_RADIUS:
                break

        # 每个起点只取同一条轨迹中的未来动作，末尾不足的部分用掩码标记。
        for index, state in enumerate(states):
            sequence = actions[index:index + chunk_size]
            length = len(sequence)
            chunk = np.zeros((chunk_size, 2), dtype=np.float32)
            chunk[:length] = sequence
            observations.append(state)
            targets.append(chunk)
            masks.append(np.arange(chunk_size) < length)

    tensors = [torch.from_numpy(np.stack(values)) for values in (observations, targets, masks)]
    return TensorDataset(*tensors)


@torch.no_grad()
def validation_mae(agent, dataset):
    states, actions, _ = dataset.tensors
    # 比较两种策略的首步动作，ACT 此时按实际推理方式使用 z=0。
    first_actions = agent.predict(states)[:, 0]
    return (first_actions - actions[:, 0]).abs().mean().item()


@torch.no_grad()
def rollout(agent, tasks, action_steps):
    trajectories = []
    for task in tasks:
        position, goal = task[:2], task[2:]
        path = [position.copy()]

        # 每次读取当前状态，执行动作块的前几步，再重新观察。
        while len(path) <= MAX_STEPS and np.linalg.norm(goal - position) > GOAL_RADIUS:
            state = torch.from_numpy(np.concatenate((position, goal))).unsqueeze(0)
            actions = agent.predict(state)[0, :action_steps].numpy()
            for action in actions:
                position = step(position, action)
                path.append(position.copy())
                if len(path) > MAX_STEPS or np.linalg.norm(goal - position) <= GOAL_RADIUS:
                    break

        trajectories.append(np.stack(path))

    distances = np.linalg.norm(np.stack([path[-1] for path in trajectories]) - tasks[:, 2:], axis=1)
    metrics = {
        "successes": int((distances <= GOAL_RADIUS).sum()),
        "episodes": len(tasks),
        "mean_final_distance": float(distances.mean()),
    }
    return metrics, trajectories


def plot_results(history, tasks, trajectories, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    fig.suptitle(title)

    epochs = range(1, len(history) + 1)
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="Training loss")
    axes[0].plot(
        epochs,
        [row["validation_action_mae"] for row in history],
        label="Validation first-action MAE",
    )
    axes[0].set(xlabel="Epoch", ylabel="Loss / MAE", title="Learning from demonstrations")
    axes[0].set_xticks(range(5, len(history) + 1, 5))
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.25)

    for i, (task, trajectory) in enumerate(zip(tasks[:4], trajectories[:4])):
        color = f"C{i}"
        axes[1].plot(*trajectory.T, lw=1.8, color=color)
        axes[1].scatter(*task[:2], facecolors="white", edgecolors=color, zorder=3)
        axes[1].scatter(*trajectory[-1], color=color, s=22, zorder=4)
        axes[1].add_patch(Circle(task[2:], GOAL_RADIUS, facecolor=color, alpha=0.24))
        axes[1].scatter(*task[2:], marker="+", color=color, s=70, zorder=3)
    axes[1].set(
        title="Paths (circle: start, dot: finish, +: goal)",
        xlabel="x",
        ylabel="y",
        xlim=(-1, 1),
        ylim=(-1, 1),
        aspect="equal",
        xticks=np.linspace(-1, 1, 5),
        yticks=np.linspace(-1, 1, 5),
    )
    axes[1].grid(alpha=0.25)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_experiment(agent_class, project_dir):
    config = json.loads((project_dir / "run" / "configs.json").read_text(encoding="utf-8"))
    seed = config["seed"]
    chunk_size = config["chunk_size"]
    action_steps = config["action_steps"]
    if not 1 <= action_steps <= chunk_size:
        raise ValueError("action_steps must be between 1 and chunk_size")
    torch.manual_seed(seed)
    torch.set_num_threads(1)

    # 训练、验证和在线评估使用不同的初始状态。
    training = demonstrations(sample_tasks(TRAIN_EPISODES, seed + 1), chunk_size)
    validation = demonstrations(sample_tasks(VALIDATION_EPISODES, seed + 2), chunk_size)
    test_tasks = sample_tasks(EVALUATION_EPISODES, seed + 3)
    batches = DataLoader(training, batch_size=config["batch_size"], shuffle=True)

    agent = agent_class(config)
    optimizer = torch.optim.Adam(agent.parameters(), lr=config["learning_rate"])
    agent.eval()
    before, _ = rollout(agent, test_tasks, action_steps)
    history = []

    for epoch in range(1, config["epochs"] + 1):
        agent.train()
        total_loss = 0.0
        for states, actions, valid in batches:
            optimizer.zero_grad()
            loss = agent.loss(states, actions, valid)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(states)

        agent.eval()
        row = {
            "epoch": epoch,
            "train_loss": total_loss / len(training),
            "validation_action_mae": validation_mae(agent, validation),
        }
        history.append(row)
        print(
            f"Epoch {epoch:2d} | training loss {row['train_loss']:.4f} | "
            f"validation MAE {row['validation_action_mae']:.4f}",
            flush=True,
        )

    after, trajectories = rollout(agent, test_tasks, action_steps)
    results = {
        "config": config,
        "task": {"step_size": STEP_SIZE, "goal_radius": GOAL_RADIUS, "max_steps": MAX_STEPS},
        "demonstrations": {
            "train_episodes": TRAIN_EPISODES,
            "validation_episodes": VALIDATION_EPISODES,
            "train_samples": len(training),
            "validation_samples": len(validation),
        },
        "evaluation": {"before": before, "after": after},
        "history": history,
    }
    output = project_dir / "output"
    output.mkdir(exist_ok=True)
    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    plot_results(history, test_tasks, trajectories, project_dir.name, output / "training.png")
    print(f"Evaluation: {after['successes']}/{len(test_tasks)} reached the goal")
