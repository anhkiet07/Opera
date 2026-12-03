#!/bin/bash
# Re-train the 12 seed-0 cells (P12/P19 x itransformer/patchtst/tmix x vanilla/OPERA) with the current code,
# plus bench_P12_warpformer_opera_s2 (NaN on first try), then sweep them.
set -u
cd /home/vmo/Opera
PY=.venv/bin/python
COMMON="--out results/raw_cls --no_csv --no_wandb --gpu_wait_mb 2500"
$PY scripts/run_benchmark.py --stage A --settings P12,P19 --backbones itransformer,patchtst,tmix $COMMON
$PY scripts/run_benchmark.py --stage C --settings P12,P19 --backbones itransformer,patchtst,tmix $COMMON
$PY scripts/run_benchmark.py --stage D --settings P12 --backbones warpformer --seeds 2 $COMMON
$PY scripts/severity_sweep.py --glob 'results/raw_cls/bench_*' --out results/sweep_cls
echo "ALL DONE"
