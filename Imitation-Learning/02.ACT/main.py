"""训练 ACT，按动作块控制小车到点。"""

import sys
from pathlib import Path

from run.agent import Agent

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.append(str(PROJECT_DIR.parent))
from experiment import run_experiment


if __name__ == "__main__":
    run_experiment(Agent, PROJECT_DIR)
