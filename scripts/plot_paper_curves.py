"""Paper versions (English, 7 in wide) of the severity curves drawn by plot_sweep_curves.py.

    python scripts/plot_paper_curves.py [--out paper/figures]

  fig3_irregular.pdf        forecasting, one row per natively irregular backbone
  fig4_regular.pdf          forecasting, one row per regular-grid backbone
  fig5_classification.pdf   classification, one row per backbone (P12, P19 and PAM pooled)
  figA1_by_dataset.pdf      forecasting, one row per setting, natively irregular backbones pooled
  figA2_classification.pdf  classification, one row per dataset and backbone type

0 = error of the clean vanilla model (same cell and seed), negative = worse. Error is MSE, 100 - AUROC (P12, P19) or
100 - accuracy (PAM). Only dataset x backbone cells with five paired seeds are used; seeds are averaged within a cell
and cells are pooled with the geometric mean. The numbers quoted in the text are printed.
"""
import argparse
import json
from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_sweep_curves import BB, NATIVE, NONNAT, PO, PV, SEEN, gmean, parse, pct

FORECAST = {"activity_h1000": "Activity 1→3 s", "activity_h2000": "Activity 2→2 s",
            "physionet_h12": "PhysioNet 12→36 h", "physionet_h36": "PhysioNet 36→12 h",
            "ushcn_6mo": "USHCN 24→6 mo", "cgmacros": "CGMacros", "noaa_isd": "NOAA ISD", "vitaldb": "VitalDB"}
CLASSIFY = {"P12": "auroc", "P19": "auroc", "PAM": "acc"}
AXES = {"random_dropout": ("Random dropout", "share of observations dropped"),
        "temporal_stride": ("Temporal stride", "keep every k-th step"),
        "variable_dropout": ("Variable dropout", "share of variables dropped"),
        "composed": ("Composed", "stride 3 + share of variable groups dropped")}
HALO = [pe.withStroke(linewidth=1.3, foreground="white")]


def load(root, datasets):
    rows = []
    for ds in datasets:
        for bb in BB:
            files = {(a, s): Path(root) / f"bench_{ds}_{bb}_{a}_s{s}.json" for a in ("vanilla", "opera") for s in range(5)}
            if not all(f.exists() for f in files.values()):
                continue
            err = {}
            for k, f in files.items():
                pc = json.loads(f.read_text())["per_condition"]
                err[k] = {c: 100 - v[CLASSIFY[ds]] if ds in CLASSIFY else v["mse"] for c, v in pc.items()}
            for c in err["vanilla", 0]:
                v, o = (np.mean([err[a, s][c] / err["vanilla", s]["identity"] for s in range(5)]) for a in ("vanilla", "opera"))
                rows += [(ds, bb, fam, sev, v, o) for fam, sev in parse(c)]
    return pd.DataFrame(rows, columns=["dataset", "backbone", "family", "severity", "v", "o"])


def pool(d, fam):
    return d[d.family.eq(fam)].groupby("severity").agg(v=("v", gmean), o=("o", gmean)).sort_index()


def num(v):
    return "0.0%" if abs(v) < .05 else pct(v)


def label(fam, x):
    if x == {"composed": -1, "temporal_stride": 1}.get(fam, 0):
        return "clean"
    return "s3" if fam == "composed" and x == 0 else f"k={x:g}" if fam == "temporal_stride" else f"{x:g}"


def draw(groups, path, row_h=.86):
    n = len(groups)
    h = row_h * n + .6
    fig, axes = plt.subplots(n, 4, figsize=(7, h), squeeze=False, gridspec_kw={"width_ratios": [1.3, .75, .9, 1.15]})
    for i, (lab, d) in enumerate(groups):
        for j, (fam, (title, xlab)) in enumerate(AXES.items()):
            ax, q = axes[i, j], pool(d, fam)
            lv, pos = list(q.index), np.arange(len(q))
            vv, oo = 100 * (1 - q.v.values), 100 * (1 - q.o.values)
            if SEEN[fam] is not None:
                ax.axvspan(-.45, lv.index(SEEN[fam]) + .4, color="#f0f1f3", lw=0, zorder=0)
            ax.axhline(0, color="#111827", lw=.5, zorder=1)
            ax.fill_between(pos, vv, oo, color="#fde68a", alpha=.5, lw=0, zorder=1)
            ax.plot(pos, vv, "--o", color=PV, lw=.9, ms=1.9, zorder=3)
            ax.plot(pos, oo, "-o", color=PO, lw=1.1, ms=1.9, zorder=4)
            kw = dict(textcoords="offset points", ha="center", fontsize=5.4, fontweight="bold", path_effects=HALO,
                      family="Liberation Sans Narrow", zorder=6)
            up, down = dict(xytext=(0, 2.2), va="bottom"), dict(xytext=(0, -2.6), va="top")
            for p, x, y in zip(pos, vv, oo):  # the better arm's number goes above its line, the other's below
                ax.annotate(num(y), (p, y), color=PO, **(up if y >= x else down), **kw)
                ax.annotate(num(x) if p else "0%", (p, x), color=PV, **(down if y >= x else up), **kw)
            lo, hi = min(vv.min(), oo.min()), max(vv.max(), oo.max(), 0)
            span = max(1, hi - lo)
            ax.set_ylim(lo - .32 * span, hi + .32 * span)
            ax.set_xlim(-.5, len(lv) - .5)
            ax.set_yticks([])
            ax.set_xticks(pos, [label(fam, x) for x in lv] if i == n - 1 else [])
            ax.tick_params(axis="x", labelsize=5.8, length=1.5, pad=1.5, width=.5)
            if i == 0:
                ax.set_title(title, fontsize=7.5, fontweight="bold", pad=3)
            if j == 0:
                ax.set_ylabel(lab, fontsize=6, labelpad=3)
            if i == n - 1:
                ax.set_xlabel(xlab, fontsize=6.2, labelpad=2)
    fig.legend(handles=[plt.Line2D([], [], color=PV, ls="--", marker="o", ms=2.5, lw=1, label="Vanilla"),
                        plt.Line2D([], [], color=PO, marker="o", ms=2.5, lw=1.2, label="OPERA"),
                        plt.Rectangle((0, 0), 1, 1, color="#f0f1f3", label="inside the training mixture")],
               loc="upper center", ncol=3, bbox_to_anchor=(.5, 1.0), frameon=False, fontsize=6.8)
    fig.subplots_adjust(left=.062, right=.998, top=1 - .38 / h, bottom=.27 / h, wspace=.04, hspace=.1)
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", dpi=220)
    plt.close(fig)
    print("->", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper/figures")
    a = ap.parse_args()
    plt.rcParams.update({"font.family": "Liberation Sans", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.linewidth": .5, "pdf.fonttype": 42, "axes.edgecolor": "#9ca3af"})
    f, c = load("results/sweep", FORECAST), load("results/sweep_cls", CLASSIFY)
    nat, reg = list(NATIVE), list(NONNAT)
    by_bb = lambda bbs: [(f"{BB[b]}\n{d.dataset.nunique()} settings", d) for b in bbs if len(d := f[f.backbone.eq(b)])]
    cls_bb = [(f"{BB[b]}\n{'irregular' if b in nat else 'regular'}", d) for b in nat + reg if len(d := c[c.backbone.eq(b)])]
    fn = f[f.backbone.isin(nat)]
    by_ds = [(f"{lab}\n{d.backbone.nunique()} backbones", d) for s, lab in FORECAST.items() if len(d := fn[fn.dataset.eq(s)])]
    cls = [(f"{s}, {t}\n{d.backbone.nunique()} backbones", d) for t, bbs in (("irregular", nat), ("regular", reg))
           for s in CLASSIFY if len(d := c[c.dataset.eq(s) & c.backbone.isin(bbs)])]
    draw(by_bb(nat), f"{a.out}/fig3_irregular")
    draw(by_bb(reg), f"{a.out}/fig4_regular")
    draw(cls_bb, f"{a.out}/fig5_classification", row_h=.78)
    draw(by_ds, f"{a.out}/figA1_by_dataset")
    draw(cls, f"{a.out}/figA2_classification")

    print("\nPooled change in error at the clean point and at each axis' hardest point (vanilla -> OPERA), and cells")
    for name, d in (("forecast irregular", fn), ("forecast regular", f[f.backbone.isin(reg)]),
                    ("cls irregular", c[c.backbone.isin(nat)]), ("cls regular", c[c.backbone.isin(reg)])):
        q = {fam: pool(d, fam) for fam in AXES}
        print(f"{name:19s} cells {len(d[['dataset', 'backbone']].drop_duplicates())} clean {100 * (q['random_dropout'].o.iloc[0] - 1):+.1f}%",
              " | ".join(f"{k} {100 * (x.v.iloc[-1] - 1):+.0f} -> {100 * (x.o.iloc[-1] - 1):+.0f}" for k, x in q.items()))
    print("\nRows where OPERA's error reduction over vanilla does not rise with severity, and rows OPERA loses at the end")
    for lab, d in by_ds + by_bb(nat) + by_bb(reg) + cls + cls_bb:
        for fam in AXES:
            q = pool(d, fam)
            g = (100 * (1 - q.o / q.v)).round(1).tolist()
            if any(b < a_ for a_, b in zip(g, g[1:])) or g[-1] <= 0:
                print(" ", lab.replace("\n", " / "), fam, g)


if __name__ == "__main__":
    main()
