"""运行连续控制实验，可指定环境名称。"""

import sys
from pathlib import Path

from run.agent import Agent

PROJECT_DIR = Path(__file__).resolve().parent
# 两个实验共用上一级目录的训练和评估流程。
sys.path.append(str(PROJECT_DIR.parent))
from continuous_control import run_experiment


if __name__ == "__main__":
    env_id = sys.argv[1] if len(sys.argv) > 1 else None
    run_experiment(Agent, PROJECT_DIR, env_id)
