#!/bin/bash
# Local SLURM node (PC-5627, one 16 GB card). The node constrains devices, so a job sees the GPU only with
# --gres=gpu:1, and only one job can hold it. This job therefore holds the card and runs one launcher per
# backbone in parallel inside it; each launcher runs its stages in order (vanilla before the opera teacher).
# Usage: sbatch -J <name> scripts/slurm/bench_local.sh <setting> <backbone,backbone,...> <stage> [<stage> ...]
#SBATCH -p main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH -o logs/%x_%j.out
set -u
cd /home/vmo/Opera
PY=/home/vmo/Opera/.venv/bin/python
SETTING=$1; BACKBONES=$2; shift 2
for B in ${BACKBONES//,/ }; do
  (
    for STAGE in "$@"; do
      $PY scripts/run_benchmark.py --stage "$STAGE" --settings "$SETTING" --backbones "$B" \
          --no_wandb --no_csv --gpu_wait_mb 16000 || echo "stage $STAGE had failures"
    done
  ) > "logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}_${B}.out" 2>&1 &
done
wait
echo "all backbones finished"
