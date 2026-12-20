# ML-Lab
[中文](README.md) | English

Machine learning algorithm implementations, with instructions and results for each experiment.

[Illustrated guide to 33 ML-Lab experiments (PDF in Chinese, 72 pages)](output/pdf/ML-Lab-Guide.pdf)

<br>

## Repository Structure

```text
ML-Lab
├── README.md
├── README.en.md
├── Classical-ML
│   └── 01.XGBoost           # Extreme Gradient Boosting
├── Deep-Learning
│   ├── 01.NeuralNetwork     # Neural network
│   ├── 02.Regression        # Regression
│   ├── 03.Classification    # Classification
│   └── 04.Transformer       # Causal self-attention
├── Imitation-Learning
│   ├── 01.BC                # Behavior Cloning
│   └── 02.ACT               # Action Chunking with Transformers
├── Reinforcement-learning
│   ├── 01.Q-learning          # Tabular Q-learning
│   ├── 02.DQN                 # Deep Q-network
│   ├── 03.DDQN                # Double DQN
│   ├── 04.PPO                 # PPO-Clip + GAE
│   ├── 05.GRPO                # Group Relative Policy Optimization
│   ├── 06.RLHF                # Reward model + PPO
│   ├── 07.DPO                 # Direct Preference Optimization
│   ├── 08.SAC                 # Soft Actor-Critic
│   ├── 09.DDPG                # Deep Deterministic Policy Gradient
│   └── 10.Multimodal-DQN      # Images and language instructions
├── Multimodal-Learning
│   ├── 01.Feature-Fusion       # Image and attribute fusion
│   ├── 02.Contrastive-Learning # Cross-modal contrastive learning
│   ├── 03.CLIP                 # Image and text alignment
│   ├── 04.Cross-Attention      # Cross-attention
│   ├── 05.Image-Captioning     # Image captioning
│   └── 06.VQA                  # Visual question answering
└── AI-Infra
    ├── 01.DDP                       # Distributed Data Parallel
    ├── 02.Mixed-Precision           # Mixed precision training
    ├── 03.Gradient-Accumulation     # Gradient accumulation
    ├── 04.Gradient-Checkpointing    # Activation checkpointing
    ├── 05.KV-Cache                  # Key-value caching
    ├── 06.Profiler                  # Training profiler
    ├── 07.Transformer-Scaling       # Transformer architecture
    ├── 08.SDPA                      # Scaled dot product attention
    ├── 09.Training-Optimization     # Training optimization
    └── 10.MatMul                    # Matrix multiplication
```

<br>

## Running the Experiments

Start from the repository root and open the directory for the experiment you want to run. To run the regression experiment, use the commands below.

```bash
cd Deep-Learning/02.Regression
python -m pip install -r requirements.txt
python main.py
```

For XGBoost, run `python -m pip install -r requirements.txt` and `python main.py` from `Classical-ML/01.XGBoost`.

For DQN and Double DQN, run `python main.py` from the corresponding experiment directory. Set training parameters in `run/configs.json`.

For PPO, run these commands from the repository root.

```bash
cd Reinforcement-learning/04.PPO
python -m pip install -r requirements.txt
python main.py
```

Set `ENV_ID` in PPO's `main.py` to select the environment. Edit that environment's settings in `run/configs.json`.

For GRPO, RLHF, DPO, SAC, and DDPG, run `python main.py` from the corresponding experiment directory.

SAC and DDPG default to `Pendulum-v1`. From either algorithm directory, run `python main.py MountainCarContinuous-v0` or `python main.py InvertedPendulum-v5` to select a different task.

For multimodal DQN, run `python -m pip install -r requirements.txt` and `python main.py` from `Reinforcement-learning/10.Multimodal-DQN`.

For BC and ACT, run `python -m pip install -r requirements.txt` and `python main.py` from the corresponding experiment directory. Both experiments use the same 2D goal-reaching simulation.

In each multimodal experiment directory, run `python -m pip install -r requirements.txt` and `python main.py`. Experiments 01–03 download data as needed. Experiment 04 uses built-in handwritten digits. Experiments 05 and 06 generate their own scenes.

The [AI Infra guide](AI-Infra/README.en.md) covers training, inference and profiling. Start with the [Transformer architecture comparison](AI-Infra/07.Transformer-Scaling/docs/README.en.md), then [test BF16 and SDPA together](AI-Infra/09.Training-Optimization/docs/README.en.md). For [10.MatMul](AI-Infra/10.MatMul/docs/README.en.md), install its local `requirements.txt` first. Run `python main.py` in each experiment directory. For the two-GPU DDP comparison, run `sbatch check.sbatch` from `AI-Infra/01.DDP` on Slurm.

<br>

## Experiments

### Classical-ML

| Folder | Name | Task |
| --- | --- | --- |
| [01.XGBoost](Classical-ML/01.XGBoost/docs/README.en.md) | XGBoost | Breast Cancer Wisconsin (Diagnostic) |

**01.XGBoost** (Chen & Guestrin, 2016 [Scalable Tree Boosting](https://arxiv.org/abs/1603.02754))

<br>

### Deep-Learning

| Folder | Name | Task |
| --- | --- | --- |
| [01.NeuralNetwork](Deep-Learning/01.NeuralNetwork/docs/README.en.md) | Forward Propagation and Backpropagation | Synthetic data |
| [02.Regression](Deep-Learning/02.Regression/docs/README.en.md) | Regression Models | Synthetic data |
| [03.Classification](Deep-Learning/03.Classification/docs/README.en.md) | Classification Model | Fashion-MNIST |
| [04.Transformer](Deep-Learning/04.Transformer/docs/README.en.md) | Transformer | Synthetic corpus |

**01.NeuralNetwork** (Rumelhart et al., 1986 [Backpropagating Errors](https://www.cs.toronto.edu/~hinton/absps/naturebp.pdf))

**02.Regression** (Yarotsky, 2017 [Deep ReLU Approximation](https://arxiv.org/abs/1610.01145))

**03.Classification** (Kingma & Ba, 2015 [Adam](https://arxiv.org/abs/1412.6980)) (Xiao et al., 2017 [Fashion-MNIST](https://arxiv.org/abs/1708.07747))

**04.Transformer** (Vaswani et al., 2017 [Attention Is All You Need](https://arxiv.org/abs/1706.03762))

<br>

### Imitation-Learning

| Folder | Name | Task |
| --- | --- | --- |
| [01.BC](Imitation-Learning/01.BC/docs/README.en.md) | Behavior Cloning | 2D goal-reaching simulation |
| [02.ACT](Imitation-Learning/02.ACT/docs/README.en.md) | Action Chunking with Transformers | 2D goal-reaching simulation |

**01.BC** (Pomerleau, 1990 [Rapidly Adapting Artificial Neural Networks for Autonomous Navigation](https://papers.neurips.cc/paper_files/paper/1990/hash/248e844336797ec98478f85e7626de4a-Abstract.html))

**02.ACT** (Zhao et al., 2023 [Action Chunking with Transformers](https://arxiv.org/abs/2304.13705))

<br>

### Reinforcement-learning

| Folder | Name | Task |
| --- | --- | --- |
| [01.Q-learning](Reinforcement-learning/01.Q-learning/docs/README.en.md) | Tabular Q-learning | Find food in an 8×8 maze with slips |
| [02.DQN](Reinforcement-learning/02.DQN/docs/README.en.md) | Deep Q-Network | CartPole-v1 |
| [03.DDQN](Reinforcement-learning/03.DDQN/docs/README.en.md) | Double Deep Q-Network | CartPole-v1 |
| [04.PPO](Reinforcement-learning/04.PPO/docs/README.en.md) | Proximal Policy Optimization (PPO-Clip) | CartPole-v1, Pendulum-v1 |
| [05.GRPO](Reinforcement-learning/05.GRPO/docs/README.en.md) | Group Relative Policy Optimization | Four-action task with group rewards |
| [06.RLHF](Reinforcement-learning/06.RLHF/docs/README.en.md) | Reinforcement Learning from Human Feedback | Four-action task with synthetic preferences and a reward model |
| [07.DPO](Reinforcement-learning/07.DPO/docs/README.en.md) | Direct Preference Optimization | Four-action task with fixed preference pairs |
| [08.SAC](Reinforcement-learning/08.SAC/docs/README.en.md) | Soft Actor-Critic | Pendulum-v1, MountainCarContinuous-v0, InvertedPendulum-v5 |
| [09.DDPG](Reinforcement-learning/09.DDPG/docs/README.en.md) | Deep Deterministic Policy Gradient | Pendulum-v1, MountainCarContinuous-v0, InvertedPendulum-v5 |
| [10.Multimodal-DQN](Reinforcement-learning/10.Multimodal-DQN/docs/README.en.md) | Multimodal DQN | Navigate an RGB grid to the red or blue target named in the instruction |

**01.Q-learning** (Watkins & Dayan, 1992 [Q-learning](https://www.gatsby.ucl.ac.uk/~dayan/papers/cjch.pdf))

**02.DQN** (Mnih et al., 2015 [Human-level Control](https://deepmind-media.storage.googleapis.com/dqn/DQNNaturePaper.pdf))

**03.DDQN** (van Hasselt et al., 2016 [Deep Double Q-learning](https://arxiv.org/abs/1509.06461))

**04.PPO** (Schulman et al., 2017 [PPO](https://arxiv.org/abs/1707.06347)) (Schulman et al., 2016 [GAE](https://arxiv.org/abs/1506.02438))

**05.GRPO** (Shao et al., 2024 [DeepSeekMath](https://arxiv.org/abs/2402.03300))

**06.RLHF** (Ouyang et al., 2022 [InstructGPT](https://arxiv.org/abs/2203.02155))

**07.DPO** (Rafailov et al., 2023 [DPO](https://arxiv.org/abs/2305.18290))

**08.SAC** (Haarnoja et al., 2018 [Soft Actor-Critic](https://proceedings.mlr.press/v80/haarnoja18b.html))

**09.DDPG** (Lillicrap et al., 2016 [Continuous Control](https://arxiv.org/abs/1509.02971))

**10.Multimodal-DQN** related work (Chaplot et al., 2018 [Task-Oriented Language Grounding](https://arxiv.org/abs/1706.07230))

<br>

### Multimodal-Learning

| Folder | Name | Task |
| --- | --- | --- |
| [01.Feature-Fusion](Multimodal-Learning/01.Feature-Fusion/docs/README.en.md) | Feature Fusion | Classify Fashion-MNIST from the upper half and lower-half attributes |
| [02.Contrastive-Learning](Multimodal-Learning/02.Contrastive-Learning/docs/README.en.md) | Cross-modal contrastive learning | Match a spoken digit to one of two handwritten digits |
| [03.CLIP](Multimodal-Learning/03.CLIP/docs/README.en.md) | Image and text alignment | Retrieve Flickr8k photos and human captions in both directions |
| [04.Cross-Attention](Multimodal-Learning/04.Cross-Attention/docs/README.en.md) | Cross-attention | Read a handwritten digit from a 3 × 3 grid using row and column words |
| [05.Image-Captioning](Multimodal-Learning/05.Image-Captioning/docs/README.en.md) | Image captioning | Describe the colors, shapes and relative positions of two objects |
| [06.VQA](Multimodal-Learning/06.VQA/docs/README.en.md) | Visual question answering | Compare two bars in a chart using the colors in a question |

**01.Feature-Fusion** (Baltrušaitis et al., 2017 [Multimodal Machine Learning](https://arxiv.org/abs/1705.09406)) (Xiao et al., 2017 [Fashion-MNIST](https://arxiv.org/abs/1708.07747))

**02.Contrastive-Learning** (Hadsell et al., 2006 [Contrastive Loss](https://doi.org/10.1109/CVPR.2006.100))

**03.CLIP** (Radford et al., 2021 [CLIP](https://arxiv.org/abs/2103.00020)) (Hodosh et al., 2013 [Flickr8k](https://doi.org/10.1613/jair.3994))

**04.Cross-Attention** (Vaswani et al., 2017 [Attention Is All You Need](https://arxiv.org/abs/1706.03762))

**05.Image-Captioning** (Vinyals et al., 2015 [Show and Tell](https://arxiv.org/abs/1411.4555))

**06.VQA** (Antol et al., 2015 [Visual Question Answering](https://openaccess.thecvf.com/content_iccv_2015/papers/Antol_VQA_Visual_Question_ICCV_2015_paper.pdf))

<br>

### AI-Infra

| Folder | Name | Task |
| --- | --- | --- |
| [01.DDP](AI-Infra/01.DDP/docs/README.en.md) | Distributed Data Parallel | Transformer training throughput on one vs. two GPUs |
| [02.Mixed-Precision](AI-Infra/02.Mixed-Precision/docs/README.en.md) | Mixed precision | Train with FP32, FP16 and BF16 |
| [03.Gradient-Accumulation](AI-Infra/03.Gradient-Accumulation/docs/README.en.md) | Gradient accumulation | Split 128 sequences into smaller batches |
| [04.Gradient-Checkpointing](AI-Infra/04.Gradient-Checkpointing/docs/README.en.md) | Activation checkpointing | Measure memory and update time |
| [05.KV-Cache](AI-Infra/05.KV-Cache/docs/README.en.md) | Key-value caching | Compare latency for 32 new tokens |
| [06.Profiler](AI-Infra/06.Profiler/docs/README.en.md) | Training profiler | Profile stages and GPU operations |
| [07.Transformer-Scaling](AI-Infra/07.Transformer-Scaling/docs/README.en.md) | Transformer architecture | Vary depth, width and heads |
| [08.SDPA](AI-Infra/08.SDPA/docs/README.en.md) | Scaled dot product attention | Compare forward and backward passes |
| [09.Training-Optimization](AI-Infra/09.Training-Optimization/docs/README.en.md) | Training optimization | Combine BF16 and SDPA in a two-layer Transformer |
| [10.MatMul](AI-Infra/10.MatMul/docs/README.en.md) | Matrix multiplication | Compare PyTorch with tiled CUDA and Triton kernels |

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

See `docs/README.en.md` in each experiment directory for the algorithm and results.

<br>

## Future Plans

| Name |
| --- |
| Time Series |
| Recommendation and Ranking |
| Graph Learning |
| Anomaly Detection |
| Causal Inference |
| Self-Supervised Representation Learning |
| Image Generation |
| LLM Post-Training |
| Model Compression and Inference Optimization |
| Semi-Supervised Learning |
| Transfer Learning |
| Federated Learning |
| Multi-Agent Reinforcement Learning |
