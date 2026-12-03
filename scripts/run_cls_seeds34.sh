#!/bin/bash
# Extend the classification severity study to 5 seeds: seeds 3,4 for P12/P19/PAM x 5 backbones x vanilla/OPERA.
# Waits for scripts/rerun_cls_fix.sh to finish first. Vanilla (stage B) before OPERA (stage D): same-seed teacher.
set -u
cd /home/vmo/Opera
while pgrep -f rerun_cls_fix.sh > /dev/null; do sleep 120; done
PY=.venv/bin/python
COMMON="--settings P12,P19,PAM --backbones mtand,warpformer,itransformer,patchtst,tmix --out results/raw_cls --no_csv --no_wandb --gpu_wait_mb 2500"
$PY scripts/run_benchmark.py --stage B $COMMON --seeds 3,4
$PY scripts/run_benchmark.py --stage D $COMMON --seeds 3,4
$PY scripts/severity_sweep.py --glob 'results/raw_cls/bench_*' --out results/sweep_cls
echo "ALL DONE"
