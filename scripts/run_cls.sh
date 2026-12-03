#!/bin/bash
# Classification severity sweep: P12/P19/PAM x 5 backbones x vanilla/OPERA x seeds 0-2, then sweep.
set -u
cd /home/vmo/Opera
PY=.venv/bin/python
COMMON="--settings P12,P19,PAM --backbones mtand,warpformer,itransformer,patchtst,tmix --out results/raw_cls --no_csv --no_wandb --gpu_wait_mb 2500"
$PY scripts/run_benchmark.py --stage A $COMMON
$PY scripts/run_benchmark.py --stage C $COMMON
$PY scripts/run_benchmark.py --stage B $COMMON --seeds 1,2
$PY scripts/run_benchmark.py --stage D $COMMON --seeds 1,2
$PY scripts/severity_sweep.py --glob 'results/raw_cls/bench_*' --out results/sweep_cls
echo "ALL DONE"
