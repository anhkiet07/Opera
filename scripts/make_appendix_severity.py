"""Appendix material for the severity benchmark: the full (setting x backbone) grid.

    python scripts/make_appendix_severity.py [--sweep results/sweep]

Writes
  paper/tables/severity_grid.tex          Table A1: every cell with five paired seeds of both arms,
                                          one panel per backbone type
  results/aggregated/severity_grid.csv    the numbers behind it

"Unseen" conditions are the ladder points outside the OPERA training mixture on the three axes the main text
reports: random dropout 0.5-0.7, stride 3, variable dropout 0.3-0.5 (stride 4 is left out, as in Figure 3).
Flags are fixed rules on the vanilla baseline and the clean condition, not on OPERA's gain:
  C  OPERA's clean MSE is more than 5% above vanilla's
  W  vanilla clean MSE is more than 1.3x the best vanilla clean MSE in the setting (weak baseline)
  X  vanilla's mean increase over the unseen conditions exceeds +5000% (baseline collapse)
"""
import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

BACKBONES = ["grud", "grafiti", "tpatchgnn", "mtand", "warpformer", "cru",
             "dlinear", "itransformer", "patchtst", "segrnn", "tmix"]
BB_LABEL = {"grud": "GRU-D", "grafiti": "GraFITi", "tpatchgnn": "t-PatchGNN", "mtand": "mTAND",
            "warpformer": "Warpformer", "cru": "CRU", "dlinear": "DLinear", "itransformer": "iTransformer",
            "patchtst": "PatchTST", "segrnn": "SegRNN", "tmix": "TMix"}
MAIN = {"grud", "grafiti", "tpatchgnn"}
IRREGULAR = ["grud", "grafiti", "tpatchgnn", "mtand", "warpformer", "cru"]
REGULAR = ["dlinear", "itransformer", "patchtst", "segrnn", "tmix"]
DATASETS = ["activity_h1000", "activity_h2000", "physionet_h12", "physionet_h36", "ushcn_6mo", "cgmacros",
            "noaa_isd", "vitaldb"]
DS_LABEL = {"activity_h1000": "Activity 1000$\\to$3000\\,ms", "activity_h2000": "Activity 2000$\\to$2000\\,ms",
            "physionet_h12": "PhysioNet 12$\\to$36\\,h", "physionet_h36": "PhysioNet 36$\\to$12\\,h",
            "ushcn_6mo": "USHCN 24$\\to$6\\,mo", "cgmacros": "CGMacros", "noaa_isd": "NOAA ISD",
            "vitaldb": "VitalDB"}
SEEDS = [0, 1, 2, 3, 4]
UNSEEN = [f"random_dropout:{x}" for x in (0.5, 0.6, 0.7)] + ["temporal_stride:3"] + \
         [f"variable_dropout:{x}" for x in (0.3, 0.4, 0.5)]


def load(sweep):
    pat = re.compile(r"^bench_(.+)_(%s)_(vanilla|opera)_s(\d+)$" % "|".join(BACKBONES))
    raw = defaultdict(dict)
    for f in glob.glob(os.path.join(sweep, "*.json")):
        m = pat.match(os.path.basename(f)[:-5])
        if m and m.group(1) in DATASETS:
            ds, bb, arm, s = m.groups()
            raw[(ds, bb, arm)][int(s)] = {c: v["mse"] for c, v in json.load(open(f))["per_condition"].items()}
    cells, partial = {}, []
    for ds in DATASETS:
        for bb in BACKBONES:
            v, o = raw.get((ds, bb, "vanilla"), {}), raw.get((ds, bb, "opera"), {})
            paired = sorted(set(v) & set(o))
            if paired == SEEDS:
                cells[(ds, bb)] = (v, o)
            elif paired or v or o:
                partial.append((ds, bb, len(paired)))
    return cells, partial


def grid_panel(rows, title, pct, big):
    """One half of the severity-grid table (forecasting cells of one backbone type)."""
    lines = ["\\begin{tabular}[t]{llrrrrrc}", "\\toprule", f"\\multicolumn{{8}}{{c}}{{\\textbf{{{title}}}}} \\\\",
             "\\midrule", "setting & backbone & $\\times$best & clean $\\Delta$ & van.\\ deg. & red. & win & flags \\\\",
             "\\midrule"]
    prev = None
    for r in rows:
        if prev is not None and r["dataset"] != prev:
            lines.append("\\midrule")
        name = DS_LABEL[r["dataset"]] if r["dataset"] != prev else ""
        bb = BB_LABEL[r["backbone"]]
        cellsx = [f"${r['clean_rel_best']:.2f}$", pct(r["opera_clean_change_pct"]),
                  big(r["vanilla_unseen_increase_pct"]), pct(r["opera_unseen_reduction_pct"], False),
                  f"${r['paired_win_pct']:.0f}\\%$", r["flags"]]
        if r["main"]:
            bb = f"\\textbf{{{bb}}}"
        lines.append(f"{name} & {bb} & " + " & ".join(cellsx) + " \\\\")
        prev = r["dataset"]
    return lines + ["\\bottomrule", "\\end{tabular}"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default="results/sweep")
    a = ap.parse_args()
    cells, partial = load(a.sweep)
    mean = lambda arm, c: np.mean([arm[s][c] for s in SEEDS])

    best = {ds: min(mean(v, "identity") for (d, _), (v, _) in cells.items() if d == ds) for ds in DATASETS}
    rows = []
    for (ds, bb), (V, O) in cells.items():
        clean = (mean(O, "identity") / mean(V, "identity") - 1) * 100
        rel = mean(V, "identity") / best[ds]
        vdeg = np.mean([(mean(V, c) / mean(V, "identity") - 1) * 100 for c in UNSEEN])
        gain = np.mean([(1 - mean(O, c) / mean(V, c)) * 100 for c in UNSEEN])
        win = 100 * np.mean([O[s][c] < V[s][c] for s in SEEDS for c in UNSEEN])
        flags = "".join(f for f, hit in (("C", clean > 5), ("W", rel > 1.3), ("X", vdeg > 5000)) if hit)
        rows.append(dict(dataset=ds, backbone=bb, main=bb in MAIN, vanilla_clean_mse=mean(V, "identity"),
                         clean_rel_best=rel, opera_clean_change_pct=clean, vanilla_unseen_increase_pct=vdeg,
                         opera_unseen_reduction_pct=gain, paired_win_pct=win, flags=flags))
    rows.sort(key=lambda r: (DATASETS.index(r["dataset"]), BACKBONES.index(r["backbone"])))

    os.makedirs("results/aggregated", exist_ok=True)
    with open("results/aggregated/severity_grid.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ---------------------------------------------------------------- Table A1
    def pct(x, signed=True):
        return f"${x:+.1f}\\%$" if signed else f"${x:.1f}\\%$"

    def big(x):
        return f"$+{x:,.0f}\\%$".replace(",", "{,}")

    lines = [
        "% Generated by scripts/make_appendix_severity.py -- do not edit by hand.",
        "\\begin{table*}[p]",
        "\\caption{Severity benchmark for forecasting: every cell with five paired seeds of both arms. "
        "\\emph{$\\times$best}: vanilla clean MSE relative to the best vanilla backbone in the setting. "
        "\\emph{Clean $\\Delta$}: OPERA's clean MSE relative to vanilla's. "
        "\\emph{Van.\\ deg.}: vanilla's mean MSE increase over clean on the seven unseen conditions "
        "(random dropout $0.5$--$0.7$, stride $3$, variable dropout $0.3$--$0.5$). "
        "\\emph{Red.}: OPERA's mean MSE reduction there. "
        "\\emph{Win}: share of (seed, condition) pairs on which OPERA's MSE is lower. "
        "Bold: the three backbones of Table~\\ref{tab:severity}. "
        "Flags: C, OPERA's clean MSE more than $5\\%$ above vanilla's; W, weak baseline ($>1.3\\times$best); "
        "X, vanilla collapses (degradation above $+5000\\%$).}",
        "\\label{tab:severity-grid}", "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
        "\\setlength{\\aboverulesep}{0.2ex}\\setlength{\\belowrulesep}{0.35ex}"]
    lines += grid_panel([r for r in rows if r["backbone"] in IRREGULAR], "Natively irregular backbones", pct, big)
    lines[-1] += "\\hfill"
    lines += grid_panel([r for r in rows if r["backbone"] in REGULAR], "Regular-grid backbones", pct, big)
    lines += ["\\end{table*}", ""]
    os.makedirs("paper/tables", exist_ok=True)
    with open("paper/tables/severity_grid.tex", "w") as f:
        f.write("\n".join(lines))

    flags = defaultdict(list)
    for r in rows:
        for f in r["flags"]:
            flags[f].append(f"{r['dataset']}/{r['backbone']}")
    print(f"{len(rows)} cells; partial (excluded): {partial}")
    for f, v in sorted(flags.items()):
        print(f, len(v), v)
    print("min reduction", min(rows, key=lambda r: r["opera_unseen_reduction_pct"])["opera_unseen_reduction_pct"],
          "cells with reduction<=0:", [(r['dataset'], r['backbone']) for r in rows if r['opera_unseen_reduction_pct'] <= 0])


if __name__ == "__main__":
    main()
