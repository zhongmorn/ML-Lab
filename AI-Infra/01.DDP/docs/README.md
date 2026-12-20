# DDP 实验 | Transformer 单卡与双卡训练
中文 | [English](README.en.md)

<br>

## 1. 目录

```text
01.DDP
├── main.py             # 分配显卡、重复实验、比较结果
├── benchmark.py        # 拆分批次、同步梯度、计时
├── configs.json        # 重复次数和每段步数
├── plot.py             # 绘制损失和吞吐量
├── check.sbatch        # 在同一节点依次跑单卡和双卡
├── requirements.txt    # 复用 Transformer 依赖
└── output              # 实验结果
```

实验直接读取 `Deep-Learning/04.Transformer` 里的[模型](../../../Deep-Learning/04.Transformer/run/model.py)、[训练配置](../../../Deep-Learning/04.Transformer/run/configs.json)和[合成语料](../../../Deep-Learning/04.Transformer/data/train.txt)。每次都从相同的随机权重开始训练。

<br>

## 2. 单卡和双卡怎样完成同一次更新

### 2.1 把同一批文本分给两张卡

输入「猫是」，模型要在「猫」的位置预测「是」。每个位置都会输出 324 个词表分数，用来计算下一个词元的交叉熵。交叉熵越小，模型给正确答案的概率通常越高。

[分布式数据并行（DDP）](https://docs.pytorch.org/docs/2.11/generated/torch.nn.parallel.DistributedDataParallel.html)让每张卡保留完整的 Transformer。双卡时启动两个进程，每个进程负责一张卡。每次更新总共仍用 32 条文本。

| 训练方式 | GPU 0 | GPU 1 | 每步处理的文本 |
| --- | --- | --- | ---: |
| 单卡 | 第 1–32 条 | — | 32 |
| 双卡 DDP | 第 1–16 条 | 第 17–32 条 | 32 |

[prepare](../benchmark.py) 先按相同种子抽取所有批次，再按进程编号 `rank` 选出每步要处理的行。`world_size` 是进程数。`indices` 的每一行对应一次更新。

```python
indices = torch.randint(len(inputs), (DEFAULT_STEPS, BATCH_SIZE))
valid_per_row = (targets != -100).sum(dim=1)
counts = valid_per_row[indices].sum(dim=1)
local_rows = indices.chunk(world_size, dim=1)[rank].contiguous()
```

<br>

### 2.2 为什么每张卡都是 16 条，还要数词元

句子有长有短。原程序把补齐位置的目标记为 `-100`，计算损失时忽略这些位置。第一批的前 16 条有 767 个有效目标，后 16 条有 739 个。直接平均两边的平均损失，会让短句较多的一边占更大权重。

记 $S_0$、$S_1$ 为两张卡上有效目标的交叉熵之和，$N$ 是这一步的有效目标总数。单卡要优化的平均损失为

$$
N=767+739=1506,\qquad L=\frac{S_0+S_1}{N}.
$$

`counts` 提前算好了每一步的 $N$。在 [update](../benchmark.py) 中，`loss_sum` 是本进程的 $S_r$，`global_tokens` 是 $N$。

```python
logits = model(x)
loss_sum = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="sum")
loss = loss_sum * world_size / global_tokens
loss.backward()
optimizer.step()
```

<br>

### 2.3 为什么反向传播前乘以 2

DDP 在 `loss.backward()` 中同步并平均两张卡的梯度。梯度告诉优化器每个参数往哪个方向调整。每张卡先将自己的损失和乘以 2 再除以 $N$，这样同步时的平均就能抵消这个 2。

$$
g=\frac{1}{2}\left(\nabla_\theta\frac{2S_0}{N}+\nabla_\theta\frac{2S_1}{N}\right)
=\nabla_\theta L.
$$

$\theta$ 是模型参数，$\nabla_\theta$ 表示对这些参数求导，$g$ 是两张卡得到的共同梯度。两边用相同的 AdamW 执行 `optimizer.step()`。浮点数相加的顺序不同，结果可能有微小差异。

<br>

## 3. 运行实验

### 本机单卡

从仓库根目录执行。先激活装有 CUDA 版 PyTorch 的环境，本机使用 `conda activate RL`。

```bash
cd AI-Infra/01.DDP
python -m pip install -r requirements.txt
python main.py
```

<br>

### 超算单卡与双卡

保留 `AI-Infra/01.DDP` 和 `Deep-Learning/04.Transformer` 的相对位置。登录 Linux 超算后，激活支持 CUDA 和 NCCL 的 PyTorch 环境。NCCL 负责 GPU 间通信。按平台要求调整 [check.sbatch](../check.sbatch) 的 `gpu` 分区名、项目账号或卡型。

从仓库根目录进入实验目录。[预检](https://slurm.schedmd.com/sbatch.html)只检查作业请求，不提交训练。

```bash
cd AI-Infra/01.DDP
python -m pip install -r requirements.txt
sbatch --test-only check.sbatch
```

确认资源和机时后，在同一目录正式提交。

```bash
sbatch check.sbatch
```

脚本一次申请同一节点的两张 GPU。先用其中一张运行 `python main.py`，再用 [torchrun](https://docs.pytorch.org/docs/2.11/elastic/run.html) 启动两个进程。

```bash
python -m torch.distributed.run --standalone --nproc-per-node=2 main.py
```

上面的双卡命令已包含在脚本中。只有进程 0 写文件。作业结果放在 `output/slurm-作业号` 下，`single.json` 和 `ddp.json` 记录两组数据，`comparison.png` 叠加两组曲线。

<br>

## 4. 实验结果

使用 2,048 条合成文本，模型有 59,796 个参数，宽度 48，单头注意力，最长 64 个词元。优化器为 AdamW，固定学习率 $0.003$，种子为 42。每种配置重复 3 次，每次更新 1,200 步，前 100 步预热。下表取吞吐量为中位数的那次运行。

| 环境 | 每卡批量 | 有效词元/秒 | 毫秒/步 | 单卡峰值显存 | 最终参考批损失 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 本机 RTX 5080 单卡 | 32 | 290,449 | 5.234 | 38.41 MiB | 0.270516 |
| 超算单卡 | 32 | 待测 | — | — | — |
| 超算双卡 DDP | 16 | 待测 | — | — | — |

[单卡记录](../output/single.json)中三次吞吐量分别为 290,449、289,374、295,460 个有效词元/秒。第 1 次的吞吐量是中位数。它用 5.757 秒完成计时的 1,100 步，共处理 1,672,173 个有效词元。固定训练参考批的损失从 5.916069 降到 0.270516。

| 左图为每 100 步的训练交叉熵，右图为预热后各段的吞吐量，虚线为整段吞吐量 |
| :---: |
| ![RTX 5080 单卡训练损失与有效词元吞吐量](../output/training.png) |

数据先放上 GPU。计时包括取批、前向传播、反向传播、梯度同步和更新。每段在 GPU 完成计算后停止计时，双卡取较慢进程的耗时。显存按 PyTorch 分配给张量的峰值统计，双卡取较大值。

设 $R_1$、$R_2$ 分别为同一超算作业中单卡和双卡每秒处理的有效词元数。`speedup` 是加速比 $S$，`efficiency` 是双卡并行效率 $E$。

$$
S=\frac{R_2}{R_1},\qquad E=\frac{S}{2}.
$$

$S>1$ 表示双卡更快。这个模型很小，梯度通信的时间可能超过省下的计算时间。只有超算的两组数据都跑完，才能判断双卡是否提速。
