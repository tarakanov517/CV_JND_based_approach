#!/bin/bash
#SBATCH --job-name=r50_5k_prep
#SBATCH --output=/home/misavinov/scratch/ws/my_space/foveated-jnd/imagenet100-resnet50-5k/logs/prep_data-%j.log
#SBATCH --error=/home/misavinov/scratch/ws/my_space/foveated-jnd/imagenet100-resnet50-5k/logs/prep_data-%j.err
#SBATCH --time=02:00:00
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
OUT_DIR="/scratch/ws/misavinov-my_space/imagenet100_k5_16in_1to1"

mkdir -p "$REPO_DIR/imagenet100-resnet50-5k/logs" "$OUT_DIR"
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR"

echo "Preparing Quantile 5xK HDF5 (int8, lossless): ${DATA_DIR} -> ${OUT_DIR}"

python imagenet100-resnet50-5k/preprocess.py \
    --data-dir "$DATA_DIR" \
    --out-dir "$OUT_DIR" \
    --splits train validation test \
    --num-channels 5 \
    --dtype int8 \
    --width-px 1920 \
    --height-px 1080 \
    --diagonal-inch 16.0 \
    --batch-size 128 \
    --num-workers 8
