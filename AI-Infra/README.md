# AI Infra | 单卡训练和推理
中文 | [English](README.en.md)

AI Infra 研究怎样用好计算资源。这里用同一套 Transformer 做对照，看看哪些操作能省显存、哪些能缩短等待时间，以及它们会不会改变计算结果。

<br>

## 1. 一张 RTX 5080 能做什么

这 10 个实验的单卡部分都在一张 16 GB 的 RTX 5080 上跑过。01 还提供超算脚本，双卡数据待测。想学怎么调模型，可以先按下面的顺序动手。

1. **看模型怎么学。** 打开 [07 的学习曲线](07.Transformer-Scaling/docs/README.md)。先看“马是”后面接“什”的概率怎样变化，再比较 2 层和 4 层在第 32 步、第 160 步的表现。
2. **找到最花时间的地方。** 打开 [06 的算子清单](06.Profiler/docs/README.md)。试着从 $8192\times256$ 的输入形状找到模型中对应的前馈层。
3. **只改一件事。** 想减少矩阵计算的显存就看 02。想知道长文本的注意力为什么吃显存就看 08。显存装不下一批数据时再试 03 和 04。
4. **放回完整模型。** [09 的四组对照](09.Training-Optimization/docs/README.md)用同一个 2 层模型分别开关 BF16 和 SDPA。比较同一列指标，确认训练更快时，验证损失仍然接近。
5. **自己写一个 GPU 算子。** 把 06 找到的前馈层尺寸带到 [10.MatMul](10.MatMul/docs/README.md)。先手算一格，再看 CUDA 和 Triton 怎样让一组线程算完一块。

想研究生成速度，直接看 05。那里用训练好的权重逐字生成，考察的是用户等多久。

| 实验 | 想解决的问题 | 单卡观察 |
| --- | --- | --- |
| [01.DDP](01.DDP/docs/README.md) | 两张卡能否一起更新同一模型？ | 已跑单卡基线，双卡留给超算 |
| [02.Mixed-Precision](02.Mixed-Precision/docs/README.md) | 哪些运算可以少用几位来存数字？ | BF16 峰值显存减少 30.2% |
| [03.Gradient-Accumulation](03.Gradient-Accumulation/docs/README.md) | 一批 128 条放不下怎么办？ | 分 8 次处理，峰值从 672.2 降到 150.9 MiB |
| [04.Gradient-Checkpointing](04.Gradient-Checkpointing/docs/README.md) | 中间结果占用太多显存怎么办？ | 重算后峰值减少 58.6%，每步耗时增加 16.4% |
| [05.KV-Cache](05.KV-Cache/docs/README.md) | 生成下一个字时能否复用上文？ | 单条生成 32 个词元从 30.35 缩短到 23.42 毫秒 |
| [06.Profiler](06.Profiler/docs/README.md) | 哪个训练阶段最耗时？ | 反向传播约占 64.0% |
| [07.Transformer-Scaling](07.Transformer-Scaling/docs/README.md) | 层数、宽度和头数怎么选？ | 2 层吞吐量是 4 层的 1.79 倍，最终损失接近 |
| [08.SDPA](08.SDPA/docs/README.md) | 为什么长文本的注意力占显存？ | 长度 1,024 时，额外峰值从 265.00 降至 28.26 MiB |
| [09.Training-Optimization](09.Training-Optimization/docs/README.md) | 两个优化一起用，完整训练能快多少？ | BF16+SDPA 两次都省 31.7% 显存，最快的组合随测量变化 |
| [10.MatMul](10.MatMul/docs/README.md) | 矩阵乘法怎样分工和复用数据？ | 前馈层尺寸上 Triton 64/4w 最快，两个大方阵上 PyTorch 最快 |

<br>

## 2. 如何运行

从仓库根目录运行。先激活装有 CUDA 版 PyTorch 的环境，例如 `conda activate RL`。下面各条实验命令可以单独运行。运行 01–09 时保留相邻的 `Deep-Learning/04.Transformer` 目录，程序会读取其中的代码、语料或已训练权重。

```bash
python -m pip install -r AI-Infra/requirements.txt
python AI-Infra/01.DDP/main.py
python AI-Infra/02.Mixed-Precision/main.py
python AI-Infra/03.Gradient-Accumulation/main.py
python AI-Infra/04.Gradient-Checkpointing/main.py
python AI-Infra/05.KV-Cache/main.py
python AI-Infra/06.Profiler/main.py
python AI-Infra/07.Transformer-Scaling/main.py
python AI-Infra/08.SDPA/main.py
python AI-Infra/09.Training-Optimization/main.py
```

10 直接生成输入矩阵。建议在单独的 CUDA 版 PyTorch 环境里安装 CUDA Python 和 Triton。

```bash
python -m pip install -r AI-Infra/10.MatMul/requirements.txt
python AI-Infra/10.MatMul/main.py
```

这台电脑可以直接用 `conda run -n RL python AI-Infra/09.Training-Optimization/main.py`。重新运行会更新该实验 `output` 中的记录和图。先看每组的 `results.json` 和 `comparison.png`。01 的本地记录和图分别是 `single.json` 和 `training.png`。

<br>

## 3. 怎么读一组结果

- **词元吞吐量**是每秒处理的有效词元数。这里一个汉字通常就是一个词元，补齐文本长度的空位不计入训练吞吐量。
- **矩阵乘法吞吐量**在 10 中用 TFLOP/s 表示，也就是每秒完成多少万亿次浮点运算。比较时要固定形状和精度。
- **每步耗时**指完成一次参数更新的时间。梯度累积时，一次更新可能包含多次前向和反向传播。
- **峰值显存**是计时期间 PyTorch 分配给张量的最大显存。驱动、其他程序和分配器预留空间另外占用显存。$1\,\mathrm{MiB}=2^{20}$ 字节。
- **验证损失**衡量模型在留出文本上预测下一个词元的误差。如果训练更快但损失明显升高，需要检查精度、梯度和样本处理。

[bench.py](bench.py) 在计时前后等待 GPU 完成计算。02–05 和 09 的 `times_s` 记录每轮秒数。设有效词元数为 $N$，多次耗时的中位数为 $t$ 秒，计时区间内更新 $U$ 次。

$$
\text{tokens/s}=\frac{N}{t},\qquad \text{ms/step}=\frac{1000t}{U}.
$$

本次开始前，显卡已有其他负载。表中的速度适合在同一实验内比较。比如 02 的 4 层短测中 BF16 节省了显存，吞吐量却略低。09 换成 2 层、加长计时后，BF16 配合 SDPA 更快。把两组实验各自的百分比相乘会误导判断。

<br>

## 4. 怎样让对照公平

[training.py](training.py) 负责 02–04 的共同步骤。[配置](configs.json) 将原来的 [Transformer 计算块](../Deep-Learning/04.Transformer/run/model.py) 叠成 4 层，宽度 256，4 个注意力头，共 3,325,764 个参数。这样更容易看清显存差异。01 和 05 使用原来较小的单层模型。

1. 从 2,048 条[合成文本](../Deep-Learning/04.Transformer/data/train.txt)中固定留出 128 条做验证，剩余 1,920 条用来建词表和训练。每个窗口最多 64 个词元。
2. 各组从同一组随机权重开始。种子为 42，AdamW 学习率固定为 $0.001$，每次更新使用相同的 128 条文本窗口。
3. 每次先更新 6 步预热，再计时 32 步，计时部分共 194,502 个有效词元。每组重复 6 次，轮换起跑顺序。表中耗时按中位数计算，显存取各次的最大值。
4. 第一次重复时，另存首步梯度与基线的最大绝对差 `max_grad_error`，并在 38 步后用 FP32 计算验证损失。每次都核对 AdamW 实际更新次数。数据准备、验证和绘图都在计时区间外。

05 直接加载[已有权重](../Deep-Learning/04.Transformer/output/weights.pt)，用每步生成的词元是否一致检查正确性。

06 用 CUDA 事件测各阶段耗时。07 和 09 都训练 160 步，07 换结构和初始化种子，09 固定结构和种子。08 只测随机张量上的注意力，显存列扣除了预先放入的输入和上游梯度。

<br>

## 5. 同一张卡上再跑一次

06–10 各自重新启动程序，保持配置不变。图对应首测。第二次运行的记录放在各自 `output/results.json` 的 `replication` 中。

| 指标 | 首测 | 复测 |
| --- | ---: | ---: |
| 06 反向传播占训练步耗时 | 64.0% | 65.9% |
| 07 两层相对四层的吞吐倍数 | 1.79× | 1.81× |
| 08 长度 1,024 时 SDPA 的局部加速比 | 5.06× | 4.41× |
| 09 只在 BF16 上加 SDPA 的吞吐提升 | 25.9% | 24.2% |
| 09 从 FP32 换成 BF16+SDPA 的吞吐提升 | 31.5% | 3.0% |
| 10 前馈层矩阵乘法中 Triton 64/4w 相对 PyTorch 的吞吐提升 | 16.2% | 12.6% |

07 的 7 种结构各有 3 个初始化种子和 8 个验证点。复测时 168 个损失值都和首测相同。09 中，BF16+SDPA 两次都省了 31.7% 的峰值显存，但最快的组合发生了变化。想看清某项改动的作用，先固定其他设置，再重复测量。
