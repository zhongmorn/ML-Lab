#!/usr/bin/env bash
#SBATCH --job-name=transformer-ddp
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=4
#SBATCH --time=00:15:00
#SBATCH --output=ddp-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1

# 提交前激活带 CUDA 和 NCCL 的 PyTorch 环境，或在这里加载集群模块。
python -c 'import torch; assert torch.cuda.device_count() >= 2 and torch.distributed.is_nccl_available(), "Need 2 visible CUDA GPUs and NCCL"'

# 同一次资源分配内先使用第 0 张卡，再启动两个训练进程。
python -u main.py
python -m torch.distributed.run --standalone --nproc-per-node=2 main.py
