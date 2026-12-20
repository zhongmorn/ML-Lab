"""小网格提供 RGB 观察和文字指令两种输入。"""

import numpy as np


GRID_SIZE = 5
ACTION_NAMES = ("up", "down", "left", "right")
ACTION_OFFSETS = ((-1, 0), (1, 0), (0, -1), (0, 1))
INSTRUCTIONS = ("go to red", "go to blue")
VOCABULARY = {"go": 0, "to": 1, "red": 2, "blue": 3}


def sample_layout(rng):
    """不放回地抽取小车、红格和蓝格的位置。"""
    cells = rng.choice(GRID_SIZE**2, size=3, replace=False)
    return tuple(divmod(int(cell), GRID_SIZE) for cell in cells)


class GridWorld:
    def __init__(self, max_steps):
        self.max_steps = max_steps

    def reset(self, layout, goal):
        self.position, self.red, self.blue = layout
        self.target, self.distractor = (self.red, self.blue) if goal == 0 else (self.blue, self.red)
        words = INSTRUCTIONS[goal].split()
        self.tokens = np.array([VOCABULARY[word] for word in words], dtype=np.int64)
        self.steps = 0
        return self.observe()

    def observe(self):
        # 目标颜色保持可见。小车到达后，其绿色通道叠加在目标原有颜色上。
        image = np.zeros((3, GRID_SIZE, GRID_SIZE), dtype=np.uint8)
        image[0, self.red[0], self.red[1]] = 1
        image[1, self.position[0], self.position[1]] = 1
        image[2, self.blue[0], self.blue[1]] = 1
        return image, self.tokens.copy()

    def step(self, action):
        row, col = self.position
        drow, dcol = ACTION_OFFSETS[action]
        row = min(max(row + drow, 0), GRID_SIZE - 1)
        col = min(max(col + dcol, 0), GRID_SIZE - 1)
        self.position = (row, col)
        self.steps += 1

        if self.position == self.target:
            reward = 1.0
        elif self.position == self.distractor:
            reward = -1.0
        else:
            reward = -0.02
        terminated = self.position in (self.target, self.distractor)
        truncated = self.steps >= self.max_steps and not terminated
        return self.observe(), reward, terminated, truncated
