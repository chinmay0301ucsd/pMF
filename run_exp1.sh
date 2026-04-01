#!/bin/bash
#SBATCH --account=bfaz-delta-gpu
#SBATCH --partition=gpuA40x4-preempt
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --mem=160g
#SBATCH --time=12:00:00
#SBATCH --gpus-per-node=4
#SBATCH --job-name=pmf_exp1
#SBATCH --output=logs/exp1_%j.out

source /work/hdd/bfaz/ctalegaonkar/miniconda3/etc/profile.d/conda.sh
conda activate pMF

cd /work/hdd/bfaz/ctalegaonkar/pMF

torchrun --nproc_per_node=$SLURM_GPUS_PER_NODE train_inverse.py \
    --config configs/exp1_lz.yaml \
    --override training.batch_size=32
