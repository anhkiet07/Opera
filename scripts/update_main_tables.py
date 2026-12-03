"""Refresh the main-text result tables (Overleaf sections/06_results.tex) from finished runs.

    python scripts/update_main_tables.py IN.tex OUT.tex

Rows whose setting was re-run (FC_NEW forecasting, results/raw; P12/P19/PAM, results/raw_cls) are rewritten; every
other row keeps its numbers. A forecasting pair is only rewritten when both arms have all five seeds.
std is the sample standard deviation (ddof=1), as in the appendix tables.
"""
import json
import os
import re
import sys

import numpy as np

SHIFT = ["random_dropout:0.7", "temporal_stride:3", "variable_dropout:0.5",
         "temporal_stride:3+variable_group_dropout:0.3"]
SEEDS = range(5)
QUITE, IRR = ["itransformer", "patchtst", "tmix"], ["grud", "mtand", "warpformer"]
FC_NEW = {("PhysioNet", "12"): "physionet_h12", ("PhysioNet", "36"): "physionet_h36",
          ("Activity", "1000"): "activity_h1000", ("Activity", "2000"): "activity_h2000",
          ("USHCN", "6mo"): "ushcn_6mo"}
CLS = {"P12 mortality": "P12", "P19 sepsis": "P19", "PAM activity": "PAM"}
METRIC = {"AUROC": "auroc", "AUPRC": "auprc", "accuracy": "acc", "precision": "precision", "recall": "recall",
          "macro F1": "f1"}
CLS_ROOT = os.environ.get("CLS_ROOT", "results/raw_cls")
kept = []


def runs(root, ds, bb, arm, metric, conds):
    """Per-seed mean over conds, or None unless all five seeds exist."""
    out = []
    for s in SEEDS:
        p = f"{root}/bench_{ds}_{bb}_{arm}_s{s}/results.json"
        if not os.path.exists(p):
            return None
        pc = json.load(open(p))["per_condition"]
        out.append(np.mean([pc[c][metric] for c in conds]))
    return np.array(out)


def pair(v, o, d, lower, std=True):
    """Formatted (vanilla, opera) cells, the better one in bold."""
    def f(x):
        return f"{x.mean():.{d}f}" + (f"{{\\scriptsize$\\pm${x.std(ddof=1):.{d}f}}}" if std else "")
    cells, m = [f(v), f(o)], [f"{x.mean():.{d}f}" for x in (v, o)]
    if m[0] != m[1]:
        i = int((o.mean() < v.mean()) == lower)
        mean, rest = m[i], cells[i][len(m[i]):]
        cells[i] = f"\\textbf{{{mean}}}{rest}"
    return cells


def table(lines, label):
    i = next(k for k, l in enumerate(lines) if l.startswith(f"\\label{{{label}}}"))
    return i, next(k for k in range(i, len(lines)) if lines[k].startswith("\\end{table*}"))


def main_forecast(L):
    a, b = table(L, "tab:main-forecast")
    ds = key = metric = None
    for k in range(a, b):
        s = L[k]
        m = re.search(r"\\multirow\{6\}\{\*\}\{(\w+)\}", s)
        ds = m.group(1) if m else ds
        m = re.search(r"\$(\d+)\\to(\d+)\\,(\w+)\$", s)
        if m:
            key = FC_NEW.get((ds, m.group(2) + "mo" if ds == "USHCN" else m.group(1)))
        m = re.search(r"& (MSE|MAE)\s*$", s)
        if m:
            metric, j = m.group(1).lower(), 0
            continue
        if "\\pm" not in s:
            continue
        bb = QUITE[j]
        j += 1
        if key is None:
            continue
        v, o = (runs("results/raw", key, bb, arm, metric, SHIFT) for arm in ("vanilla", "opera"))
        if v is None or o is None:
            kept.append(f"main-forecast {key} {bb} {metric}")
            continue
        end = " \\\\" if s.rstrip().endswith("\\\\") else ""
        L[k] = "& " + " & ".join(pair(v * 100, o * 100, 1 if ds == "USHCN" else 2, True)) + end


def ushcn_clean(L):
    a, b = table(L, "tab:ushcn")
    metric, on = None, False
    delta = {"MSE": [[], []], "MAE": [[], []]}
    for k in range(a, b):
        s = L[k]
        if "$\\to$" in s:
            on = "$\\to$6\\," in s
        m = re.search(r"& (MSE|MAE) & ", s)
        if not m:
            continue
        metric = m.group(1)
        head, body = s[:m.end()], s[m.end():].replace("\\\\", "").split("&")
        if "textit{mean}" in s:
            x = [np.mean(d) for d in delta[metric]]
            L[k] = head + f" &  & ${x[0]:+.1f}$\\% &  &  & ${x[1]:+.1f}$\\% \\\\"
            continue
        if on:
            new = []
            for i, bb in enumerate(QUITE[:2]):
                v, o = (runs("results/raw", "ushcn_6mo", bb, arm, metric.lower(), ["identity"]) * 100
                        for arm in ("vanilla", "opera"))
                d = 100 * (1 - o.mean() / v.mean())
                new += pair(v, o, 1, True, std=False) + [f"${d:+.1f}$\\%"]
                delta[metric][i].append(d)
            L[k] = head + " & ".join(new) + " \\\\"
        else:
            for i in (0, 1):
                delta[metric][i].append(float(re.search(r"\$([+-][\d.]+)\$", body[3 * i + 2]).group(1)))
                v, o = body[3 * i].strip(), body[3 * i + 1].strip()
                if re.fullmatch(r"[\d.]+", v) and re.fullmatch(r"[\d.]+", o) and float(v) < float(o):
                    body[3 * i] = f" \\textbf{{{v}}} "  # the caption bolds the better arm, whichever it is
            L[k] = head + "&".join(body).strip() + " \\\\"


def classify(L, label, conds, bbs, delta):
    """delta: None (no column), 'points' or 'error' (relative change on 100 - metric)."""
    a, b = table(L, label)
    ds, D = None, [[] for _ in bbs]
    for k in range(a, b):
        s = L[k]
        if "textit{mean}" in s and "$\\Delta$" in s:
            L[k] = "\\textit{mean} & $\\Delta$" + "".join(f" &  &  & ${np.mean(d):+.1f}$\\%" for d in D) + " \\\\"
            continue
        f = [x.strip() for x in s.split("&")]
        if len(f) < 4 or f[1] not in METRIC:
            continue
        ds = f[0] or ds
        if ds not in CLS:
            continue
        cells = []
        for i, bb in enumerate(bbs):
            v, o = (runs(CLS_ROOT, CLS[ds], bb, arm, METRIC[f[1]], conds) for arm in ("vanilla", "opera"))
            cells += pair(v, o, 2, False)
            if delta == "points":
                cells.append(f"${o.mean() - v.mean():+.2f}$")
            elif delta == "error":
                D[i].append(100 * (1 - (100 - o.mean()) / (100 - v.mean())))
                cells.append(f"${D[i][-1]:+.1f}$\\%")
        L[k] = f"{f[0]} & {f[1]} & " + " & ".join(cells) + " \\\\"


def main():
    L = open(sys.argv[1]).read().split("\n")
    main_forecast(L)
    ushcn_clean(L)
    classify(L, "tab:main-classify", SHIFT, QUITE, None)
    classify(L, "tab:clean-classify", ["identity"], QUITE[:2], "points")
    classify(L, "tab:irr-cls-shift", SHIFT, IRR, "error")
    classify(L, "tab:irr-cls-clean", ["identity"], IRR, "error")
    txt = "\n".join(L).replace(" GRU-D on P12 mortality was not run; those cells are left as ---.", "")
    open(sys.argv[2], "w").write(txt)
    print("kept (incomplete re-run):", *kept, sep="\n  ")


if __name__ == "__main__":
    main()
