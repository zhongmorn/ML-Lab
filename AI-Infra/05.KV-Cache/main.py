import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from bench import measure, save, setup, summarize
from run.config import CHECKPOINT
from run.predict import load_eval_questions, load_model
from tools.batch import encode


def forward_chunk(model, tokens, cache):
    """复用 04.Transformer 的单层权重，返回下一词分数和这一层的 K、V。"""
    block = model.block
    attention = block.attention
    batch, length = tokens.shape
    offset = 0 if cache is None else cache[0].size(2)

    # 提示词从位置 0 开始。命中缓存后，输入仅含最新的一个词元。
    positions = model.position_encoding[offset:offset + length]
    x = model.token_embedding(tokens) + positions
    qkv = attention.qkv(block.attention_norm(x))
    qkv = qkv.reshape(batch, length, 3, attention.num_heads, attention.head_dim)
    query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
    if cache is not None:
        key = torch.cat((cache[0], key), dim=2)
        value = torch.cat((cache[1], value), dim=2)

    # 整段输入要挡住未来位置。单个新词只会看到过去和自己。
    scores = (query @ key.transpose(-2, -1)) / math.sqrt(attention.head_dim)
    if length > 1:
        future = torch.ones(length, offset + length, dtype=torch.bool, device=x.device).triu(offset + 1)
        scores = scores.masked_fill(future, float("-inf"))
    context = scores.softmax(dim=-1) @ value
    context = context.transpose(1, 2).reshape(batch, length, -1)
    x = x + attention.projection(context)
    x = x + block.ffn(block.ffn_norm(x))
    logits = model.lm_head(model.output_norm(x[:, -1]))
    return logits, (key, value)


def generate(model, prompt, count, use_cache, trace=None):
    # 每个请求使用自己的缓存。两种路径都只选择概率最高的下一个词元。
    tokens, cache = prompt, None
    for _ in range(count):
        chunk = tokens if cache is None else tokens[:, -1:]
        logits, kv = forward_chunk(model, chunk, cache)
        cache = kv if use_cache else None
        tokens = torch.cat((tokens, logits.argmax(dim=1, keepdim=True)), dim=1)
        if trace is not None:
            trace.append(logits)
    return tokens


def verify(model, prompt, count):
    # 在计时外逐步对照原模型，避免只比较速度而漏掉错误的生成结果。
    traces = [[], []]
    full = generate(model, prompt, count, False, traces[0])
    cached = generate(model, prompt, count, True, traces[1])
    torch.testing.assert_close(full, cached, rtol=0, atol=0)
    errors = []
    for i in range(count):
        original = model(full[:, :prompt.size(1) + i])[:, -1]
        for trace in traces:
            errors.append((original - trace[i]).abs().amax())
            torch.testing.assert_close(original.argmax(1), trace[i].argmax(1), atol=0, rtol=0)
    return full[0, -count:].tolist(), torch.stack(errors).max().item()


@torch.inference_mode()
def main():
    setup()
    config = json.loads((ROOT / "configs.json").read_text(encoding="utf-8"))
    model, vocab = load_model(CHECKPOINT)
    model = model.cuda().eval()
    question = load_eval_questions()[0]
    prefix = [vocab.index("<BOS>"), *encode(question, vocab)]
    count = config["new_tokens"]
    if len(prefix) + count - 1 > len(model.position_encoding):
        raise ValueError("生成长度超过原模型的位置编码范围。")
    results = {}
    for batch in config["batch_sizes"]:
        prompt = torch.tensor([prefix], device="cuda").repeat(batch, 1)
        generated, error = verify(model, prompt, count)
        trials = {False: [], True: []}

        # 先预热，再交替运行两种方式。每次生成都从同一提示词重新开始。
        def run(use_cache):
            for _ in range(config["generations_per_trial"]):
                generate(model, prompt, count, use_cache)

        run(False)
        run(True)
        for trial in range(config["repeats"]):
            for use_cache in ((False, True) if trial % 2 == 0 else (True, False)):
                trials[use_cache].append(measure(lambda: run(use_cache)))

        for enabled, timings in trials.items():
            row = summarize(timings)
            seconds = row["median_s"] / config["generations_per_trial"]
            name = f"{batch} KV" if enabled else f"{batch} full"
            row.update(batch=batch, cache=enabled, ms_per_batch=1000 * seconds,
                       tokens_per_s=batch * count / seconds, max_logit_error=error)
            results[name] = row
            print(f"{name} | {seconds*1000:.3f} ms | {row['tokens_per_s']:,.0f} tokens/s | "
                  f"max error {error:.3g}", flush=True)

    report = {"config": config, "prompt": question, "prefix": prefix, "results": results,
              "generated_ids": generated, "text": "".join(vocab[i] for i in generated)}
    save(ROOT, report, "KV cache", [
        ("ms_per_batch", f"Time for {count} new tokens per request (ms)", ".2f"),
        ("tokens_per_s", "Generated tokens / second", ",.0f"),
    ])


if __name__ == "__main__":
    main()
