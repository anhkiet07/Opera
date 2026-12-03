#!/bin/bash
# Local SLURM node: severity sweep (scripts/severity_sweep.py) of finished bench runs, one process per backbone
# in parallel on the one card. The sweep replays the protocol conditions and refuses to write a run whose
# replay does not match results.json, so a failure here is a real mismatch, not something to switch off.
# Usage: sbatch -J <name> scripts/slurm/sweep_local.sh <setting,setting,...> <backbone,backbone,...>
#SBATCH -p main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH -o logs/%x_%j.out
set -u
cd /home/vmo/Opera
PY=/home/vmo/Opera/.venv/bin/python
SETTINGS=$1; BACKBONES=$2
for B in ${BACKBONES//,/ }; do
  GLOBS=()
  for S in ${SETTINGS//,/ }; do
    GLOBS+=("results/raw/bench_${S}_${B}_vanilla_s[0-9]" "results/raw/bench_${S}_${B}_opera_s[0-9]")
  done
  $PY scripts/severity_sweep.py --glob "${GLOBS[@]}" --out results/sweep \
      > "logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}_${B}.out" 2>&1 &
done
wait
echo "all backbones finished"
