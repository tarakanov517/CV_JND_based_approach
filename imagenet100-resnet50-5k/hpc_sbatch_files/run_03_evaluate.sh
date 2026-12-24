#!/bin/bash
#SBATCH --job-name=r50_5k_eval
#SBATCH --output=/home/misavinov/scratch/ws/my_space/foveated-jnd/imagenet100-resnet50-5k/logs/eval_k5-%j.log
#SBATCH --error=/home/misavinov/scratch/ws/my_space/foveated-jnd/imagenet100-resnet50-5k/logs/eval_k5-%j.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --partition=rocky

module purge
module load Python
source activate jnd_env

set -euo pipefail

REPO_DIR="/home/misavinov/scratch/ws/my_space/foveated-jnd"
DATA_DIR="/scratch/ws/misavinov-my_space/imagenet100"
H5_DIR="/scratch/ws/misavinov-my_space/imagenet100_k5_16in_1to1"
RGB_CKPT="/home/misavinov/weights/imagenet100-resnet50/rgb/best.pt"
K5_CKPT="/home/misavinov/weights/imagenet100-resnet50-5k/k5/best.pt"
OUT_DIR="${REPO_DIR}/imagenet100-resnet50-5k/results/k5"

mkdir -p "$REPO_DIR/imagenet100-resnet50-5k/logs" "$OUT_DIR"
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR"

echo "Evaluating ResNet-50 Quantile 5xK -> ${OUT_DIR}"

python imagenet100-resnet50-5k/val.py \
    --data-dir "$DATA_DIR" \
    --h5-dir "$H5_DIR" \
    --num-channels 5 \
    --rgb-ckpt "$RGB_CKPT" \
    --k5-ckpt "$K5_CKPT" \
    --out-dir "$OUT_DIR" \
    --batch-size 64 \
    --num-workers 8 \
    --eps 1 2 4 8 \
    --pgd-steps 10
