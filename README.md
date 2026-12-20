# ML-Lab
中文 | [English](README.en.md)

机器学习算法实现，记录各实验的运行方法和结果。

[ML-Lab 算法图解 · 33 个实验的原理、代码与结果（PDF，72 页）](output/pdf/ML-Lab-Guide.pdf)

<br>

## 目录

```text
ML-Lab
├── README.md
├── README.en.md
├── Classical-ML
│   └── 01.XGBoost           # 极端梯度提升
├── Deep-Learning
│   ├── 01.NeuralNetwork     # 神经网络
│   ├── 02.Regression        # 回归
│   ├── 03.Classification    # 分类
│   └── 04.Transformer       # 因果自注意力
├── Imitation-Learning
│   ├── 01.BC                # 行为克隆
│   └── 02.ACT               # 用 Transformer 预测动作块
├── Reinforcement-learning
│   ├── 01.Q-learning          # 表格型 Q-learning
│   ├── 02.DQN                 # 深度 Q 网络
│   ├── 03.DDQN                # 双重深度 Q 网络
│   ├── 04.PPO                 # PPO-Clip + GAE
│   ├── 05.GRPO                # 组相对策略优化
│   ├── 06.RLHF                # 奖励模型 + PPO
│   ├── 07.DPO                 # 直接偏好优化
│   ├── 08.SAC                 # 软演员-评论家
│   ├── 09.DDPG                # 深度确定性策略梯度
│   └── 10.Multimodal-DQN      # 图像与语言指令
├── Multimodal-Learning
│   ├── 01.Feature-Fusion       # 图像与属性特征融合
│   ├── 02.Contrastive-Learning # 跨模态对比学习
│   ├── 03.CLIP                 # 图文对齐
│   ├── 04.Cross-Attention      # 交叉注意力
│   ├── 05.Image-Captioning     # 图像描述生成
│   └── 06.VQA                  # 视觉问答
└── AI-Infra
    ├── 01.DDP                       # 分布式数据并行
    ├── 02.Mixed-Precision           # 混合精度训练
    ├── 03.Gradient-Accumulation     # 梯度累积
    ├── 04.Gradient-Checkpointing    # 激活重计算
    ├── 05.KV-Cache                  # 键值缓存
    ├── 06.Profiler                  # 训练性能分析
    ├── 07.Transformer-Scaling       # Transformer 结构对照
    ├── 08.SDPA                      # 缩放点积注意力
    ├── 09.Training-Optimization     # 训练优化对照
    └── 10.MatMul                    # 矩阵乘法
```

<br>

## 运行实验

从仓库根目录进入对应的实验目录。以下是运行回归实验的命令。

```bash
cd Deep-Learning/02.Regression
python -m pip install -r requirements.txt
python main.py
```

XGBoost 在 `Classical-ML/01.XGBoost` 中运行 `python -m pip install -r requirements.txt` 和 `python main.py`。

DQN 和 Double DQN 在各自的实验目录中运行 `python main.py`，训练参数在 `run/configs.json` 中设置。

运行 PPO 时，从仓库根目录执行以下命令。

```bash
cd Reinforcement-learning/04.PPO
python -m pip install -r requirements.txt
python main.py
```

在 PPO 的 `main.py` 中用 `ENV_ID` 选择环境，参数在 `run/configs.json` 的对应条目中设置。

GRPO、RLHF、DPO、SAC 和 DDPG 在各自的实验目录中运行 `python main.py`。

SAC 和 DDPG 默认运行 `Pendulum-v1`。在对应算法目录运行 `python main.py MountainCarContinuous-v0` 或 `python main.py InvertedPendulum-v5` 可以切换任务。

多模态 DQN 在 `Reinforcement-learning/10.Multimodal-DQN` 中运行 `python -m pip install -r requirements.txt` 和 `python main.py`。

BC 和 ACT 在各自的实验目录中运行 `python -m pip install -r requirements.txt` 和 `python main.py`。两个实验使用同一个二维到点仿真任务。

多模态实验在各自的目录中运行 `python -m pip install -r requirements.txt` 和 `python main.py`。01–03 首次运行时按需下载数据，04 使用内置手写数字，05 和 06 直接生成场景。

[AI Infra 单卡实验指南](AI-Infra/README.md)介绍训练、推理和性能分析。可先看 [Transformer 结构对照](AI-Infra/07.Transformer-Scaling/docs/README.md)，再看 [BF16 和 SDPA 组合](AI-Infra/09.Training-Optimization/docs/README.md)。[10.MatMul](AI-Infra/10.MatMul/docs/README.md) 先安装该目录的 `requirements.txt`。在对应目录执行 `python main.py`。DDP 双卡对照在 `AI-Infra/01.DDP` 中通过 Slurm 运行 `sbatch check.sbatch`。

<br>

## 实验入口

### Classical-ML

| 文件 | 名称 | 任务 |
| --- | --- | --- |
| [01.XGBoost](Classical-ML/01.XGBoost/docs/README.md) | XGBoost | 乳腺癌数据集 |

**01.XGBoost** (Chen & Guestrin, 2016 [Scalable Tree Boosting](https://arxiv.org/abs/1603.02754))

<br>

### Deep-Learning

| 文件 | 名称 | 任务 |
| --- | --- | --- |
| [01.NeuralNetwork](Deep-Learning/01.NeuralNetwork/docs/README.md) | 正向传播与反向传播 | 合成数据 |
| [02.Regression](Deep-Learning/02.Regression/docs/README.md) | 回归模型 | 合成数据 |
| [03.Classification](Deep-Learning/03.Classification/docs/README.md) | 分类模型 | Fashion-MNIST |
| [04.Transformer](Deep-Learning/04.Transformer/docs/README.md) | Transformer | 合成语料 |

**01.NeuralNetwork** (Rumelhart et al., 1986 [Backpropagating Errors](https://www.cs.toronto.edu/~hinton/absps/naturebp.pdf))

**02.Regression** (Yarotsky, 2017 [Deep ReLU Approximation](https://arxiv.org/abs/1610.01145))

**03.Classification** (Kingma & Ba, 2015 [Adam](https://arxiv.org/abs/1412.6980)) (Xiao et al., 2017 [Fashion-MNIST](https://arxiv.org/abs/1708.07747))

**04.Transformer** (Vaswani et al., 2017 [Attention Is All You Need](https://arxiv.org/abs/1706.03762))

<br>

### Imitation-Learning

| 文件 | 名称 | 任务 |
| --- | --- | --- |
| [01.BC](Imitation-Learning/01.BC/docs/README.md) | 行为克隆 | 二维到点仿真 |
| [02.ACT](Imitation-Learning/02.ACT/docs/README.md) | 用 Transformer 预测动作块 | 二维到点仿真 |

**01.BC** (Pomerleau, 1990 [Rapidly Adapting Artificial Neural Networks for Autonomous Navigation](https://papers.neurips.cc/paper_files/paper/1990/hash/248e844336797ec98478f85e7626de4a-Abstract.html))

**02.ACT** (Zhao et al., 2023 [Action Chunking with Transformers](https://arxiv.org/abs/2304.13705))

<br>

### Reinforcement-learning

| 文件 | 名称 | 任务 |
| --- | --- | --- |
| [01.Q-learning](Reinforcement-learning/01.Q-learning/docs/README.md) | 表格型 Q-learning | 在 8×8 打滑迷宫中找食物 |
| [02.DQN](Reinforcement-learning/02.DQN/docs/README.md) | 深度 Q 网络 | CartPole-v1 |
| [03.DDQN](Reinforcement-learning/03.DDQN/docs/README.md) | 双重深度 Q 网络 | CartPole-v1 |
| [04.PPO](Reinforcement-learning/04.PPO/docs/README.md) | 近端策略优化（PPO-Clip） | CartPole-v1、Pendulum-v1 |
| [05.GRPO](Reinforcement-learning/05.GRPO/docs/README.md) | 组相对策略优化 | 四动作任务，使用组内奖励 |
| [06.RLHF](Reinforcement-learning/06.RLHF/docs/README.md) | 基于人类反馈的强化学习 | 四动作任务，合成偏好与奖励模型 |
| [07.DPO](Reinforcement-learning/07.DPO/docs/README.md) | 直接偏好优化 | 四动作任务，固定偏好对 |
| [08.SAC](Reinforcement-learning/08.SAC/docs/README.md) | 软演员-评论家 | Pendulum-v1、MountainCarContinuous-v0、InvertedPendulum-v5 |
| [09.DDPG](Reinforcement-learning/09.DDPG/docs/README.md) | 深度确定性策略梯度 | Pendulum-v1、MountainCarContinuous-v0、InvertedPendulum-v5 |
| [10.Multimodal-DQN](Reinforcement-learning/10.Multimodal-DQN/docs/README.md) | 多模态 DQN | 按指令在 RGB 网格中找红色或蓝色目标 |

**01.Q-learning** (Watkins & Dayan, 1992 [Q-learning](https://www.gatsby.ucl.ac.uk/~dayan/papers/cjch.pdf))

**02.DQN** (Mnih et al., 2015 [Human-level Control](https://deepmind-media.storage.googleapis.com/dqn/DQNNaturePaper.pdf))

**03.DDQN** (van Hasselt et al., 2016 [Deep Double Q-learning](https://arxiv.org/abs/1509.06461))

**04.PPO** (Schulman et al., 2017 [PPO](https://arxiv.org/abs/1707.06347)) (Schulman et al., 2016 [GAE](https://arxiv.org/abs/1506.02438))

**05.GRPO** (Shao et al., 2024 [DeepSeekMath](https://arxiv.org/abs/2402.03300))

**06.RLHF** (Ouyang et al., 2022 [InstructGPT](https://arxiv.org/abs/2203.02155))

**07.DPO** (Rafailov et al., 2023 [DPO](https://arxiv.org/abs/2305.18290))

**08.SAC** (Haarnoja et al., 2018 [Soft Actor-Critic](https://proceedings.mlr.press/v80/haarnoja18b.html))

**09.DDPG** (Lillicrap et al., 2016 [Continuous Control](https://arxiv.org/abs/1509.02971))

**10.Multimodal-DQN** 相关工作 (Chaplot et al., 2018 [Task-Oriented Language Grounding](https://arxiv.org/abs/1706.07230))

<br>

### Multimodal-Learning

| 文件 | 名称 | 任务 |
| --- | --- | --- |
| [01.Feature-Fusion](Multimodal-Learning/01.Feature-Fusion/docs/README.md) | 特征融合 | 用上半图和轮廓属性识别 Fashion-MNIST 服饰 |
| [02.Contrastive-Learning](Multimodal-Learning/02.Contrastive-Learning/docs/README.md) | 跨模态对比学习 | 听一段录音，从两张手写数字中选一张 |
| [03.CLIP](Multimodal-Learning/03.CLIP/docs/README.md) | 图文对齐 | Flickr8k 照片与人工描述双向检索 |
| [04.Cross-Attention](Multimodal-Learning/04.Cross-Attention/docs/README.md) | 交叉注意力 | 按行列词读取手写数字九宫格 |
| [05.Image-Captioning](Multimodal-Learning/05.Image-Captioning/docs/README.md) | 图像描述生成 | 描述两个图形的颜色、形状与相对位置 |
| [06.VQA](Multimodal-Learning/06.VQA/docs/README.md) | 视觉问答 | 根据颜色提问，比较柱状图中两根柱子的高度 |

**01.Feature-Fusion** (Baltrušaitis et al., 2017 [Multimodal Machine Learning](https://arxiv.org/abs/1705.09406)) (Xiao et al., 2017 [Fashion-MNIST](https://arxiv.org/abs/1708.07747))

**02.Contrastive-Learning** (Hadsell et al., 2006 [Contrastive Loss](https://doi.org/10.1109/CVPR.2006.100))

**03.CLIP** (Radford et al., 2021 [CLIP](https://arxiv.org/abs/2103.00020)) (Hodosh et al., 2013 [Flickr8k](https://doi.org/10.1613/jair.3994))

**04.Cross-Attention** (Vaswani et al., 2017 [Attention Is All You Need](https://arxiv.org/abs/1706.03762))

**05.Image-Captioning** (Vinyals et al., 2015 [Show and Tell](https://arxiv.org/abs/1411.4555))

**06.VQA** (Antol et al., 2015 [Visual Question Answering](https://openaccess.thecvf.com/content_iccv_2015/papers/Antol_VQA_Visual_Question_ICCV_2015_paper.pdf))

<br>

### AI-Infra

| 文件 | 名称 | 任务 |
| --- | --- | --- |
| [01.DDP](AI-Infra/01.DDP/docs/README.md) | 分布式数据并行 | Transformer 单卡与双卡训练吞吐量对比 |
| [02.Mixed-Precision](AI-Infra/02.Mixed-Precision/docs/README.md) | 混合精度 | FP32、FP16、BF16 训练对比 |
| [03.Gradient-Accumulation](AI-Infra/03.Gradient-Accumulation/docs/README.md) | 梯度累积 | 每次更新 128 条，比较不同小批次 |
| [04.Gradient-Checkpointing](AI-Infra/04.Gradient-Checkpointing/docs/README.md) | 激活重计算 | Transformer 训练显存与耗时 |
| [05.KV-Cache](AI-Infra/05.KV-Cache/docs/README.md) | 键值缓存 | 比较生成 32 个词元的延迟 |
| [06.Profiler](AI-Infra/06.Profiler/docs/README.md) | 训练性能分析 | 定位训练耗时和算子开销 |
| [07.Transformer-Scaling](AI-Infra/07.Transformer-Scaling/docs/README.md) | Transformer 结构对照 | 层数、宽度、注意力头数 |
| [08.SDPA](AI-Infra/08.SDPA/docs/README.md) | 缩放点积注意力 | 显式注意力与 SDPA 的前向和反向 |
| [09.Training-Optimization](AI-Infra/09.Training-Optimization/docs/README.md) | 训练优化对照 | 两层 Transformer 的 BF16 与 SDPA 组合 |
| [10.MatMul](AI-Infra/10.MatMul/docs/README.md) | 矩阵乘法 | PyTorch、CUDA 与 Triton 分块并行对照 |

**01.DDP** (Li et al., 2020 [PyTorch Distributed](https://arxiv.org/abs/2006.15704))

**02.Mixed-Precision** (Micikevicius et al., 2018 [Mixed Precision Training](https://arxiv.org/abs/1710.03740))

**03.Gradient-Accumulation** (Piao et al., 2021 [Micro-Batch Processing](https://arxiv.org/abs/2110.12484))

**04.Gradient-Checkpointing** (Chen et al., 2016 [Sublinear Memory Cost](https://arxiv.org/abs/1604.06174))

**05.KV-Cache** (Shazeer, 2019 [Fast Transformer Decoding](https://arxiv.org/abs/1911.02150))

**06.Profiler** (PyTorch [Profiler](https://docs.pytorch.org/docs/2.11/profiler.html))

**07.Transformer-Scaling** (Vaswani et al., 2017 [Attention Is All You Need](https://arxiv.org/abs/1706.03762))

**08.SDPA** (Rabe & Staats, 2021 [Memory-Efficient Attention](https://arxiv.org/abs/2112.05682))

**09.Training-Optimization** (Micikevicius et al., 2018 [Mixed Precision Training](https://arxiv.org/abs/1710.03740)) ([PyTorch SDPA](https://docs.pytorch.org/docs/2.11/generated/torch.nn.functional.scaled_dot_product_attention.html))

**10.MatMul** (Tillet et al., 2019 [Triton](https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf)) ([CUDA Shared Memory](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#shared-memory))

实验原理和结果见各实验目录中的 `docs/README.md`。

<br>

## 未来计划

| 名称 |
| --- |
| 时间序列 |
| 推荐与排序 |
| 图学习 |
| 异常检测 |
| 因果推断 |
| 自监督表征学习 |
| 图像生成 |
| 大模型后训练 |
| 模型压缩与推理优化 |
| 半监督学习 |
| 迁移学习 |
| 联邦学习 |
| 多智能体强化学习 |
