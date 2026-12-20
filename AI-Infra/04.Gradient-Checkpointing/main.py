import sys
from pathlib import Path

from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from training import compare


def make_step(model, optimizer, recompute):
    def step(x, y):
        optimizer.zero_grad(set_to_none=True)
        hidden = model.embed(x)

        # 开启时保留每个计算块的输入，在反向传播时重新算出所需的中间结果。
        for block in model.block:
            if recompute:
                hidden = checkpoint(block, hidden, use_reentrant=False)
            else:
                hidden = block(hidden)

        logits = model.lm_head(model.output_norm(hidden))
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        loss.backward()
        optimizer.step()

    return step


if __name__ == "__main__":
    compare(ROOT, "Activation checkpointing", {"Standard": False, "Recompute": True}, make_step)
