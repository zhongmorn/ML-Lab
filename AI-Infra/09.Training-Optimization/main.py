"""在两层 Transformer 中交叉验证精度和注意力实现对整步训练的影响。"""
import json
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from training import CONFIG, compare


class SDPAAttention(nn.Module):
    def __init__(self, original):
        super().__init__()
        # 沿用原来的两组权重，优化器仍然更新同一批参数。
        self.qkv = original.qkv
        self.projection = original.projection
        self.num_heads = original.num_heads
        self.head_dim = original.head_dim

    def forward(self, x):
        batch, length, width = x.shape
        qkv = self.qkv(x).reshape(batch, length, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        # 只替换缩放、因果遮罩、softmax 和加权求和这段计算。
        context = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
        return self.projection(context.transpose(1, 2).reshape(batch, length, width))


def make_step(model, optimizer, option):
    use_bf16, use_sdpa = option
    if use_sdpa:
        for block in model.block:
            block.attention = SDPAAttention(block.attention)

    def step(x, y):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(x)
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        loss.backward()
        optimizer.step()

    return step


if __name__ == "__main__":
    local = json.loads((ROOT / "configs.json").read_text(encoding="utf-8"))
    config = {**CONFIG, "layers": local["layers"], "repeats": local["repeats"],
              "timed_steps": local["total_steps"] - CONFIG["warmup_steps"]}
    # 第一列开关 BF16，第二列开关 SDPA。四组使用相同的初始化与抽样顺序。
    modes = {
        "FP32": (False, False), "FP32+SDPA": (False, True),
        "BF16": (True, False), "BF16+SDPA": (True, True),
    }
    compare(ROOT, "Transformer training", modes, make_step, config)
