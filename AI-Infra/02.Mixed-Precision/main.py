import sys
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from training import compare


def make_step(model, optimizer, dtype):
    # 只有 FP16 启用损失缩放，保留 FP32 模型参数。
    scaler = torch.amp.GradScaler("cuda", init_scale=1024, enabled=dtype == torch.float16)

    def step(x, y):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
            logits = model(x)
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())

        # 反向传播在 autocast 外进行。缩放器在更新前还原梯度。
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    return step


if __name__ == "__main__":
    modes = {"FP32": torch.float32, "FP16": torch.float16, "BF16": torch.bfloat16}
    compare(ROOT, "Mixed precision", modes, make_step)
