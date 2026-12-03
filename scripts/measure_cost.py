"""Re-time training and inference on one machine, so that Vanilla and OPERA are comparable.

    python scripts/measure_cost.py --dataset physionet_h12 [--backbones grud ...] [--epochs 2]

The costs stored with the PhysioNet forecasting runs are not comparable: the same configuration can
differ by 3x between seeds. This re-runs each saved seed-0 config for a few epochs, one at a time, in a scratch
folder (no W&B, benchmark results untouched) and stores the last epoch's time in results/aggregated/cost_timing.csv.
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import tempfile

BACKBONES = ["grud", "grafiti", "tpatchgnn", "mtand", "warpformer", "dlinear", "itransformer", "patchtst", "segrnn", "tmix"]
OUT = "results/aggregated/cost_timing.csv"
FIELDS = ["dataset", "backbone", "arm", "n_params", "train_s_per_epoch", "infer_ms_per_series", "peak_gpu_mem_mb"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--raw", default="results/raw")
    ap.add_argument("--backbones", nargs="*", default=BACKBONES)
    ap.add_argument("--epochs", type=int, default=2)
    a = ap.parse_args()
    rows = {}
    if os.path.exists(OUT):
        rows = {(r["dataset"], r["backbone"], r["arm"]): r for r in csv.DictReader(open(OUT))}
    for bb in a.backbones:
        for arm in ("vanilla", "opera"):
            run = f"bench_{a.dataset}_{bb}_{arm}_s0"
            cfg = os.path.join(a.raw, run, "config.yaml")
            if not os.path.exists(cfg):
                print("skip", run, flush=True)
                continue
            with tempfile.TemporaryDirectory() as tmp:
                p = subprocess.run([sys.executable, "scripts/train.py", "--config", cfg, "--seed", "0", "--name", run,
                                    "--out", tmp, "--no_wandb", "--conditions", "identity",
                                    "--set", f"training.epochs={a.epochs}"], capture_output=True, text=True)
                res = os.path.join(tmp, run, "results.json")
                if not os.path.exists(res):
                    print("FAILED", run, p.stderr[-600:], flush=True)
                    continue
                cost = json.load(open(res))["cost"]
                log = open(os.path.join(tmp, run, "train.log")).read()
            times = [float(x) for x in re.findall(r"^epoch \d+ .*\((\d+\.\d)s\)", log, re.M)]
            rows[(a.dataset, bb, arm)] = dict(
                dataset=a.dataset, backbone=bb, arm=arm, n_params=cost["n_params"], train_s_per_epoch=times[-1],
                infer_ms_per_series=cost["infer_ms_per_series"], peak_gpu_mem_mb=cost["peak_gpu_mem_mb"])
            print(run, times, round(cost["infer_ms_per_series"], 3), round(cost["peak_gpu_mem_mb"]), flush=True)
            with open(OUT, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                w.writeheader()
                w.writerows(rows.values())


if __name__ == "__main__":
    main()
