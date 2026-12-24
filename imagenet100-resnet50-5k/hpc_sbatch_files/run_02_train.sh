#!/bin/bash
#SBATCH --job-name=r50_5k_trn
#SBATCH --output=/home/misavinov/scratch/ws/my_space/foveated-jnd/imagenet100-resnet50-5k/logs/train_k5-%j.log
#SBATCH --error=/home/misavinov/scratch/ws/my_space/foveated-jnd/imagenet100-resnet50-5k/logs/train_k5-%j.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=6
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --partition=rocky

module purge
module load Python
source activate jnd_env

set -euo pipefail

REPO_DIR="/home/misavinov/scratch/ws/my_space/foveated-jnd"
H5_DIR="/scratch/ws/misavinov-my_space/imagenet100_k5_16in_1to1"
OUT_DIR="/home/misavinov/weights/imagenet100-resnet50-5k"
RES_DIR="${REPO_DIR}/imagenet100-resnet50-5k/results/k5"

mkdir -p "$REPO_DIR/imagenet100-resnet50-5k/logs" "$OUT_DIR" "$RES_DIR"
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR"

echo "Training ResNet-50 Quantile 5xK -> weights:${OUT_DIR}/k5, results:${RES_DIR}"

python imagenet100-resnet50-5k/train.py \
    --h5-dir "$H5_DIR" \
    --num-channels 5 \
    --out-dir "$OUT_DIR" \
    --results-dir "$RES_DIR" \
    --epochs 100 \
    --warmup-epochs 5 \
    --batch-size 128 \
    --lr 1e-3 \
    --weight-decay 1e-2 \
    --label-smoothing 0.1 \
    --cutmix-prob 0.5 \
    --cutmix-alpha 1.0 \
    --num-workers 6
