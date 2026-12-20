import sys
from pathlib import Path

from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from training import CONFIG, compare


def make_step(model, optimizer, micro_batch):
    def step(x, y):
        # 整个大批次只清空一次梯度。-100 对应补齐位置。
        optimizer.zero_grad(set_to_none=True)
        valid_tokens = (y != -100).sum()
        for part_x, part_y in zip(x.split(micro_batch), y.split(micro_batch)):
            logits = model(part_x)
            loss_sum = F.cross_entropy(logits.flatten(0, 1), part_y.flatten(), reduction="sum")
            (loss_sum / valid_tokens).backward()

        # 所有小批次的梯度已累加，再更新一次权重。
        optimizer.step()

    return step


if __name__ == "__main__":
    sizes = [CONFIG["batch_size"], *CONFIG["micro_batches"]]
    compare(ROOT, "Gradient accumulation", {str(size): size for size in sizes}, make_step)
