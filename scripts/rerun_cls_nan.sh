#!/bin/bash
# Re-train bench_P12_warpformer_opera_s2 (val logits went NaN at epoch 16 twice without clipping)
# with grad-norm clipping 1.0, then sweep only that cell.
set -u
cd /home/vmo/Opera
PY=.venv/bin/python
$PY scripts/train.py --config configs/P12_distillation.yaml --seed 2 --name bench_P12_warpformer_opera_s2 \
  --out results/raw_cls \
  --conditions identity,random_dropout:0.7,temporal_stride:3,variable_dropout:0.5,temporal_stride:3+variable_group_dropout:0.3 \
  --set model.backbone=warpformer distillation.teacher_ckpt=results/raw_cls/bench_P12_warpformer_vanilla_s2/model.pt \
        training.grad_clip=1.0 --no_wandb || { echo "TRAIN FAILED"; exit 1; }
$PY scripts/severity_sweep.py --glob 'results/raw_cls/bench_P12_warpformer_opera_s2' --out results/sweep_cls
echo "ALL DONE"
