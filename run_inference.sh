#!/bin/bash
#SBATCH --account=bfaz-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16g
#SBATCH --time=00:30:00
#SBATCH --gpus-per-node=1
#SBATCH --job-name=pmf_infer
#SBATCH --output=logs/infer_%j.out

source /work/hdd/bfaz/ctalegaonkar/miniconda3/etc/profile.d/conda.sh
conda activate pMF
pip install requests -q

python evaluate.py sample \
    --workdir ./outputs/inference \
    --ckpt-path /work/hdd/bfaz/ctalegaonkar/pMF/weights/pMF-B-16.pt \
    --model pmfDiT_B_16 \
    --num-sampling-steps 1 \
    --cfg-omega 7.5 \
    --interval-min 0.1 \
    --interval-max 0.8
