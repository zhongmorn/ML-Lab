import sys
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

# 直接复用原实验的模型、语料和训练配置。
TRANSFORMER = Path(__file__).resolve().parents[2] / "Deep-Learning" / "04.Transformer"
sys.path.insert(0, str(TRANSFORMER))

from run.config import BATCH_SIZE, DEFAULT_SEED, DEFAULT_STEPS, LEARNING_RATE, MODEL_CONFIG
from run.model import TransformerLM
from run.train import build_vocab, load_training_texts
from tools.batch import language_model_rows


def load_data():
    texts = load_training_texts()
    vocab = build_vocab(texts)
    inputs, targets = language_model_rows(texts, vocab, MODEL_CONFIG["max_length"])
    return inputs, targets, len(vocab)


def prepare(data, rank, world_size, device):
    # 与原实验保持相同的随机数顺序，先初始化网络，再抽参考批和训练批。
    inputs, targets, vocab_size = data
    torch.manual_seed(DEFAULT_SEED)
    net = TransformerLM(vocab_size, **MODEL_CONFIG)
    reference = torch.randint(len(inputs), (BATCH_SIZE,))
    indices = torch.randint(len(inputs), (DEFAULT_STEPS, BATCH_SIZE))

    # 每个进程都知道整批的有效词元数，只为自己的那一半做前向传播。
    valid_per_row = (targets != -100).sum(dim=1)
    counts = valid_per_row[indices].sum(dim=1)
    local_rows = indices.chunk(world_size, dim=1)[rank].contiguous()
    net = net.to(device)
    if world_size > 1:
        ids = [device.index] if device.type == "cuda" else None
        # 正余弦位置编码固定不变，不用每步广播。
        net = DDP(net, device_ids=ids, broadcast_buffers=False)
    return net, reference, local_rows.to(device), counts


def update(model, optimizer, x, y, global_tokens, world_size):
    # PAD 的标签为 -100，交叉熵只累计真实目标。DDP 会在反向传播时平均梯度。
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    loss_sum = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="sum")
    loss = loss_sum * world_size / global_tokens
    loss.backward()
    optimizer.step()
    return loss_sum.detach()


@torch.no_grad()
def reference_loss(model, inputs, targets, reference):
    logits = model(inputs[reference])
    return F.cross_entropy(logits.flatten(0, 1), targets[reference].flatten()).item()


def benchmark(data, rank, world_size, device, block_steps):
    net, reference, rows, counts = prepare(data, rank, world_size, device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=LEARNING_RATE)
    inputs, targets = data[0].to(device), data[1].to(device)
    reference = reference.to(device)
    model = net.module if world_size > 1 else net
    initial = reference_loss(model, inputs, targets, reference)

    # 提前把数据和抽样计划放上显卡，计时段内不逐步读取 GPU 结果。
    token_counts = counts.to(device)
    losses = torch.empty(DEFAULT_STEPS, device=device)
    durations = []
    for start in range(0, DEFAULT_STEPS, block_steps):
        stop = min(start + block_steps, DEFAULT_STEPS)
        if start == block_steps:
            torch.cuda.reset_peak_memory_stats(device)
        if world_size > 1:
            dist.barrier()
        torch.cuda.synchronize(device)
        begin = perf_counter()
        for step in range(start, stop):
            batch = rows[step]
            losses[step] = update(net, optimizer, inputs[batch], targets[batch],
                                  token_counts[step], world_size)
        torch.cuda.synchronize(device)
        durations.append(perf_counter() - begin)

    # 在计时结束后汇总损失。每段取最慢的进程，显存取单卡峰值中的最大值。
    peak = torch.cuda.max_memory_allocated(device) / 1024**2
    stats = torch.tensor([*durations, peak], device=device, dtype=torch.float64)
    if world_size > 1:
        dist.all_reduce(losses, op=dist.ReduceOp.SUM)
        dist.all_reduce(stats, op=dist.ReduceOp.MAX)
    final = reference_loss(model, inputs, targets, reference)
    losses = losses.cpu()
    durations = stats[:-1].tolist()
    blocks = []
    for i, seconds in enumerate(durations):
        start = i * block_steps
        stop = min(start + block_steps, DEFAULT_STEPS)
        tokens = counts[start:stop].sum().item()
        blocks.append({
            "step": stop,
            "loss": losses[start:stop].sum().item() / tokens,
            "tokens_per_second": tokens / seconds,
        })

    # 第一段用于预热。所有重复都从相同的初始权重重新训练。
    seconds = sum(durations[1:])
    timed_tokens = counts[block_steps:].sum().item()
    return {
        "initial_loss": initial,
        "final_loss": final,
        "timed_tokens": timed_tokens,
        "seconds": seconds,
        "ms_per_step": 1000 * seconds / (DEFAULT_STEPS - block_steps),
        "tokens_per_second": timed_tokens / seconds,
        "peak_mib": stats[-1].item(),
        "blocks": blocks,
    }
