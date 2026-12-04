"""Detailed appendix tables for the severity benchmark, in the style of the reference tables in
"bảng và kết quả mẫu/" (raw metric values, mean +- std over five paired seeds, both arms side by side).

    python scripts/make_detail_tables.py [--sweep results/sweep]

Writes
  paper/tables/detail_irregular.tex, detail_regular.tex   one file per backbone type, each with a forecasting and a
                                           classification table of the same layout: rows = dataset x backbone x arm;
                                           columns = two metrics x five conditions (SHOWN), for the backbones of DETAIL
  paper/tables/detail_cost.tex             one cost table: forecasting (PhysioNet 12->36 h, timed by
                                           scripts/measure_cost.py) | classification (P12)
  results/aggregated/detail_accuracy.csv, detail_classification.csv   every backbone and every condition of COLUMNS

Only (setting, backbone) cells with all five seeds of both arms are reported. Values of a setting are scaled by a
power of ten (stated in the row label) so that vanilla's clean value has one digit before the decimal point.
"""
import argparse
import csv
import glob
import json
import math
import os
import re
from collections import defaultdict

import numpy as np

BACKBONES = ["grud", "grafiti", "tpatchgnn", "mtand", "warpformer", "cru",
             "dlinear", "itransformer", "patchtst", "segrnn", "tmix"]
BB_LABEL = {"grud": "GRU-D", "grafiti": "GraFITi", "tpatchgnn": "t-PatchGNN", "mtand": "mTAND",
            "warpformer": "Warpformer", "cru": "CRU", "dlinear": "DLinear", "itransformer": "iTransformer",
            "patchtst": "PatchTST", "segrnn": "SegRNN", "tmix": "TMix"}
# backbones of the detail tables, the same three per type for both tasks
DETAIL = [("natively irregular backbones", "irregular", ["grud", "grafiti", "tpatchgnn"]),
          ("regular-grid backbones", "regular", ["itransformer", "patchtst", "tmix"])]
# row spacing per file: the regular-grid tables have fewer rows, so they are opened up to fill their page equally
STRETCH = {"irregular": 0.93, "regular": 1.13}
COST_BACKBONES = ["grud", "grafiti", "tpatchgnn", "mtand", "warpformer", "itransformer", "patchtst", "tmix"]
DATASETS = ["activity_h1000", "activity_h2000", "physionet_h12", "physionet_h36", "ushcn_6mo", "cgmacros",
            "noaa_isd", "vitaldb"]
# (first line, second line) of the setting label
DS_LABEL = {"activity_h1000": ("Activity", "1000$\\to$3000\\,ms"), "activity_h2000": ("Activity", "2000$\\to$2000\\,ms"),
            "physionet_h12": ("PhysioNet", "12$\\to$36\\,h"), "physionet_h36": ("PhysioNet", "36$\\to$12\\,h"),
            "ushcn_6mo": ("USHCN", "24$\\to$6\\,mo"), "cgmacros": ("CGMacros", ""), "noaa_isd": ("NOAA ISD", ""),
            "vitaldb": ("VitalDB", "")}
SEEDS = [0, 1, 2, 3, 4]
METRICS = [("mse", "MSE"), ("mae", "MAE")]

# Representative columns: (group header, sub header, condition key, outside the training mixture?)
# Training mixture: random dropout <= 0.4, stride <= 2, variable dropout <= 0.2.
COLUMNS = [
    ("Clean", "", "identity", False),
    ("Random dropout", "0.1", "random_dropout:0.1", False),
    ("Random dropout", "0.3", "random_dropout:0.3", False),
    ("Random dropout", "0.5", "random_dropout:0.5", True),
    ("Random dropout", "0.7", "random_dropout:0.7", True),
    ("Stride", "2", "temporal_stride:2", False),
    ("Stride", "3", "temporal_stride:3", True),
    ("Variable dropout", "0.3", "variable_dropout:0.3", True),
    ("Variable dropout", "0.5", "variable_dropout:0.5", True),
    ("Composed", "s3+g0.3", "temporal_stride:3+variable_group_dropout:0.3", True),
]
# Classification: dataset -> (label, class, (metric key, label) of each table); all metrics in percent, higher better
CLS = {"P12": ("P12", "mortality", [("auroc", "AUROC"), ("auprc", "AUPRC")]),
       "P19": ("P19", "sepsis", [("auroc", "AUROC"), ("auprc", "AUPRC")]),
       "PAM": ("PAM", "activity", [("acc", "accuracy"), ("f1", "macro F1")])}
# Conditions shown in the detail tables (all but the first lie outside the training mixture)
SHOWN = [("Clean", "identity"), ("Drop 0.5", "random_dropout:0.5"), ("Stride 3", "temporal_stride:3"),
         ("Var. 0.5", "variable_dropout:0.5"), ("Composed", "temporal_stride:3+variable_group_dropout:0.3")]
ARMS = [("vanilla", "Vanilla"), ("opera", "OPERA")]


def load(sweep, datasets):
    pat = re.compile(r"^bench_(.+)_(%s)_(vanilla|opera)_s(\d+)$" % "|".join(BACKBONES))
    acc = defaultdict(dict)
    for f in glob.glob(os.path.join(sweep, "*.json")):
        m = pat.match(os.path.basename(f)[:-5])
        if m and m.group(1) in datasets:
            ds, bb, arm, s = m.groups()
            acc[(ds, bb, arm)][int(s)] = json.load(open(f))["per_condition"]
    cells = {}
    for ds in datasets:
        for bb in BACKBONES:
            v, o = acc.get((ds, bb, "vanilla"), {}), acc.get((ds, bb, "opera"), {})
            if sorted(set(v) & set(o)) == SEEDS:
                cells[(ds, bb)] = {"vanilla": v, "opera": o}
    return cells


def stat(runs, cond, metric):
    x = np.array([runs[s][cond][metric] for s in SEEDS], dtype=float)
    return x.mean(), x.std(ddof=1)


def exponent(x):
    return math.floor(math.log10(x)) if x > 0 else 0


def fmt_num(x, ref):
    """Three significant digits relative to the magnitude of ref (the scaled mean)."""
    d = 2 if ref < 10 else (1 if ref < 100 else 0)
    return f"{x:,.{d}f}".replace(",", "{,}")


def csv_rows(cells, metrics_of):
    return [dict(dataset=ds, backbone=bb, metric=k, arm=arm, condition=key, mean=m, std=sd)
            for (ds, bb), c in cells.items() for k, _ in metrics_of(ds) for arm, _ in ARMS
            for _, _, key, _ in COLUMNS for m, sd in [stat(c[arm], key, k)]]


def detail_tables(cells, task, datasets, metrics_of, heads, label_of, higher, notes):
    """{backbone type: table lines}. Both tasks go through here, so their layout is identical."""
    out, n = {}, len(SHOWN)
    for tname, suffix, tbbs in DETAIL:
        if task == "Forecasting" and suffix == "irregular":
            cap = (f"{task}, {tname}: test error without (Vanilla) and with OPERA, mean $\\pm$ standard deviation over "
                   "five paired seeds. \\emph{Drop}: random dropout; \\emph{Var.}: variable dropout; \\emph{Composed}: "
                   "stride $3$ with variable-group dropout $0.3$. All columns but \\emph{Clean} lie outside the "
                   "training mixture. Bold marks the better arm. " + notes)
        else:
            cap = f"{task}, {tname}; layout as Table~\\ref{{tab:detail-fc-irregular}}. " + notes * (suffix == "irregular")
        lines = [
            "\\begin{table*}[!t]", f"\\caption{{{cap.strip()}}}",
            f"\\label{{tab:detail-{'fc' if task == 'Forecasting' else 'cls'}-{suffix}}}",
            "\\centering", "\\scriptsize",
            f"\\setlength{{\\tabcolsep}}{{4.5pt}}\\renewcommand{{\\arraystretch}}{{{STRETCH[suffix]}}}",
            "\\setlength{\\aboverulesep}{0.2ex}\\setlength{\\belowrulesep}{0.35ex}",
            "\\resizebox{\\ifdim\\width>\\textwidth\\textwidth\\else\\width\\fi}{!}{%",
            "\\begin{tabular}{lll" + "c" * n + "@{\\hspace{10pt}}" + "c" * n + "}", "\\toprule",
            f" & & & \\multicolumn{{{n}}}{{c}}{{{heads[0]}}} & \\multicolumn{{{n}}}{{c}}{{{heads[1]}}} \\\\",
            f"\\cmidrule(lr){{4-{3 + n}}}\\cmidrule(lr){{{4 + n}-{3 + 2 * n}}}",
            "Dataset & Backbone & Method & " + " & ".join([h for h, _ in SHOWN] * 2) + " \\\\"]
        for ds in datasets:
            bbs = [b for b in tbbs if (ds, b) in cells]
            if not bbs:
                continue
            lines.append("\\midrule")
            scale = {k: 1.0 if higher else 10.0 ** -exponent(min(stat(cells[(ds, b)]["vanilla"], "identity", k)[0]
                                                                 for b in bbs)) for k, _ in metrics_of(ds)}
            left = label_of(ds, scale)
            for bb in bbs:
                c = cells[(ds, bb)]
                for r, (arm, alabel) in enumerate(ARMS):
                    row = []
                    for k, _ in metrics_of(ds):
                        for _, key in SHOWN:
                            m, sd = stat(c[arm], key, k)
                            o = stat(c["opera" if arm == "vanilla" else "vanilla"], key, k)[0]
                            m, sd, o = m * scale[k], sd * scale[k], o * scale[k]
                            txt = (f"{m:.1f}\\,$\\pm$\\,{sd:.1f}" if higher else
                                   f"{fmt_num(m, m)}\\,$\\pm$\\,{fmt_num(sd, m)}")
                            row.append(f"\\textbf{{{txt}}}" if (m > o if higher else m < o) else txt)
                    lines.append(f"{left.pop(0) if left else ''} & {BB_LABEL[bb] if r == 0 else ''} & {alabel} & "
                                 + " & ".join(row) + " \\\\")
        out[suffix] = lines + ["\\bottomrule", "\\end{tabular}}", "\\end{table*}", ""]
    return out


def fc_label(ds, scale):
    name = [x for x in DS_LABEL[ds] if x]
    return name + [f"{k.upper()} \\smash{{$\\times10^{{{-round(math.log10(v))}}}$}}" for k, v in scale.items() if v != 1]


def cls_label(ds, scale):
    return [CLS[ds][0], CLS[ds][1]]


def cost_table(timing_csv, raw_cls):
    """Forecasting | classification, one row per backbone run on both tasks."""
    fc = {}
    if os.path.exists(timing_csv):
        fc = {(r["backbone"], r["arm"]): r for r in csv.DictReader(open(timing_csv)) if r["dataset"] == "physionet_h12"}
    keys = ["n_params", "infer_ms_per_series", "train_s_per_epoch", "peak_gpu_mem_mb"]

    def cls(bb, arm):
        runs = [json.load(open(os.path.join(raw_cls, f"bench_P12_{bb}_{arm}_s{s}", "results.json")))["cost"] for s in SEEDS]
        return {k: float(np.mean([r["train_time_per_epoch_s" if k == "train_s_per_epoch" else k] for r in runs]))
                for k in keys}

    def panel(title, get):
        lines = ["\\begin{tabular}[t]{lrrrrrr}", "\\toprule", f"\\multicolumn{{7}}{{c}}{{\\textbf{{{title}}}}} \\\\",
                 "\\midrule", " & & infer. & \\multicolumn{2}{c}{train (s/epoch)} & \\multicolumn{2}{c}{memory (MB)} \\\\",
                 "\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
                 "backbone & params & (ms) & Vanilla & OPERA & Vanilla & OPERA \\\\", "\\midrule"]
        for bb in COST_BACKBONES:
            v, o = get(bb, "vanilla"), get(bb, "opera")
            if v is None or o is None:
                lines.append(f"{BB_LABEL[bb]} & -- & -- & -- & -- & -- & -- \\\\")
                continue
            v, o = ({k: float(x[k]) for k in keys} for x in (v, o))
            row = [f"{v['n_params']:,.0f}", f"{v['infer_ms_per_series']:.2f}", f"{v['train_s_per_epoch']:.1f}",
                   f"{o['train_s_per_epoch']:.1f}", f"{v['peak_gpu_mem_mb']:,.0f}", f"{o['peak_gpu_mem_mb']:,.0f}"]
            lines.append(f"{BB_LABEL[bb]} & " + " & ".join(row).replace(",", "{,}") + " \\\\")
        return lines + ["\\bottomrule", "\\end{tabular}"]

    left = panel("Forecasting (PhysioNet 12$\\to$36\\,h)", lambda b, a: fc.get((b, a)))
    left[-1] += "\\hfill"
    return ["% Generated by scripts/make_detail_tables.py -- do not edit by hand.", "\\begin{table*}[!t]",
            "\\caption{Computational cost on one GPU, without (Vanilla) and with OPERA. Inference is per series.}",
            "\\label{tab:cost}", "\\scriptsize", "\\setlength{\\tabcolsep}{6pt}\\renewcommand{\\arraystretch}{0.93}",
            "\\setlength{\\aboverulesep}{0.2ex}\\setlength{\\belowrulesep}{0.35ex}"] + \
        left + panel("Classification (P12)", cls) + ["\\end{table*}", ""]


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default="results/sweep")
    ap.add_argument("--timing", default="results/aggregated/cost_timing.csv")
    ap.add_argument("--sweep_cls", default="results/sweep_cls")
    ap.add_argument("--raw_cls", default="results/raw_cls")
    ap.add_argument("--out", default="paper/tables")
    a = ap.parse_args()
    cells = load(a.sweep, DATASETS)
    cls_cells = load(a.sweep_cls, list(CLS))
    fc_metrics, cls_metrics = (lambda ds: METRICS), (lambda ds: CLS[ds][2])
    fc = detail_tables(cells, "Forecasting", DATASETS, fc_metrics, ("MSE", "MAE"), fc_label, False,
                       "Values are multiplied by the power of ten under the dataset name.")
    cls = detail_tables(cls_cells, "Classification", list(CLS), cls_metrics,
                        ("AUROC (P12, P19) / accuracy (PAM)", "AUPRC (P12, P19) / macro F1 (PAM)"), cls_label, True,
                        "Values are in percent, higher is better.")
    head = ["% Generated by scripts/make_detail_tables.py -- do not edit by hand.", ""]
    tables = {f"detail_{suffix}": head + fc[suffix] + cls[suffix] for _, suffix, _ in DETAIL}
    tables["detail_cost"] = cost_table(a.timing, a.raw_cls)
    os.makedirs(a.out, exist_ok=True)
    for name, lines in tables.items():
        with open(os.path.join(a.out, name + ".tex"), "w") as f:
            f.write("\n".join(lines))
    os.makedirs("results/aggregated", exist_ok=True)
    write_csv("results/aggregated/detail_accuracy.csv", csv_rows(cells, fc_metrics))
    write_csv("results/aggregated/detail_classification.csv", csv_rows(cls_cells, cls_metrics))
    print(f"{len(cells)} forecasting and {len(cls_cells)} classification cells -> {a.out}/detail_*.tex")


if __name__ == "__main__":
    main()
