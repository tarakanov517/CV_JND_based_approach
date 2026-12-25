#!/bin/bash
#SBATCH --job-name=r50_5k_espl
#SBATCH --output=/home/misavinov/scratch/ws/my_space/foveated-jnd/imagenet100-resnet50-5k/logs/eval_split-%A_task%a.log
#SBATCH --error=/home/misavinov/scratch/ws/my_space/foveated-jnd/imagenet100-resnet50-5k/logs/eval_split-%A_task%a.err
#SBATCH --array=0-3
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=8
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --partition=rocky,gpu-ef-quick,test

module purge
module load Python
source activate jnd_env

set -euo pipefail

REPO_DIR="/home/misavinov/scratch/ws/my_space/foveated-jnd"
DATA_DIR="/scratch/ws/misavinov-my_space/imagenet100"
H5_DIR="/scratch/ws/misavinov-my_space/imagenet100_k5_16in_1to1"
RGB_CKPT="/home/misavinov/weights/imagenet100-resnet50/rgb/best.pt"
K5_CKPT="/home/misavinov/weights/imagenet100-resnet50-5k/k5/best.pt"
RES_ROOT="${REPO_DIR}/imagenet100-resnet50-5k/results"

EPSILONS=(1 2 4 8)
EPS="${EPSILONS[$SLURM_ARRAY_TASK_ID]}"
SHARD_DIR="${RES_ROOT}/k5/eps_${EPS}"

mkdir -p "$REPO_DIR/imagenet100-resnet50-5k/logs" "$SHARD_DIR"
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR"

EXTRA_ARGS=""
if [ "$EPS" -ne 1 ]; then
    EXTRA_ARGS="--skip-clean"
fi

echo "Evaluating ResNet-50 Quantile 5xK shard: eps=${EPS}/255 (task ${SLURM_ARRAY_TASK_ID}/3)"

python imagenet100-resnet50-5k/val.py \
    --data-dir "$DATA_DIR" \
    --h5-dir "$H5_DIR" \
    --num-channels 5 \
    --rgb-ckpt "$RGB_CKPT" \
    --k5-ckpt "$K5_CKPT" \
    --out-dir "$SHARD_DIR" \
    --batch-size 64 \
    --num-workers 8 \
    --eps "$EPS" \
    --pgd-steps 10 \
    --no-summary \
    $EXTRA_ARGS

python imagenet100-resnet50-5k/merge_eval_results.py --results-root "$RES_ROOT"
