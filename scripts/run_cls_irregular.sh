#!/bin/bash
# Classification severity study for the three natively irregular backbones of the main severity figure
# (GRU-D, GraFITi, t-PatchGNN): P12/P19/PAM x vanilla/OPERA x seeds 0-4 = 90 cells, then sweep.
# Pass 1 = everything except GRU-D on P12 (fast, ~8-12 h); pass 2 = GRU-D on P12 (slow, ~1-5 h per cell).
# Vanilla before OPERA within each pass: OPERA's frozen teacher is the same-seed vanilla checkpoint.
set -u
cd /home/vmo/Opera
PY=.venv/bin/python
COMMON="--out results/raw_cls --no_csv --no_wandb --gpu_wait_mb 2500"
sweep () { $PY scripts/severity_sweep.py --glob 'results/raw_cls/bench_*' --out results/sweep_cls; }
run_pass () {   # $1 settings, $2 backbones
  for st in A C B D; do
    $PY scripts/run_benchmark.py --stage $st --settings "$1" --backbones "$2" $COMMON
  done
}
echo "=== pass 1: tpatchgnn,grafiti on P12,P19,PAM + grud on P19,PAM"
run_pass P12,P19,PAM tpatchgnn,grafiti
run_pass P19,PAM grud
sweep
echo "PASS 1 DONE"
echo "=== pass 2: grud on P12"
run_pass P12 grud
sweep
echo "ALL DONE"
