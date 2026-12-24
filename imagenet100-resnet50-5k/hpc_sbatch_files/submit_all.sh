#!/bin/bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p logs

J1=$(sbatch --parsable hpc_sbatch_files/run_01_prepare.sh)
J2=$(sbatch --parsable --dependency=afterok:${J1} hpc_sbatch_files/run_02_train.sh)
J3=$(sbatch --parsable --dependency=afterok:${J2} hpc_sbatch_files/run_03_eval_split.sh)

echo "Submitted Quantile 5xK pipeline:"
echo "  1. Prepare   (CPU pool, int8): job ${J1}"
echo "  2. Train     (ResNet-50 5ch):  job ${J2} (afterok:${J1})"
echo "  3. EvalSplit (array 0-3):      job ${J3} (afterok:${J2})"
