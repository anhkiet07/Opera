"""Severity figures split by task and by backbone type.

    python scripts/plot_severity_by_task.py [--out paper/figures]

  fig3_forecasting.pdf, fig4_classification.pdf   Vanilla vs OPERA only: rows = backbone type, columns = shift axis
  figA1_by_dataset.pdf    heatmap, OPERA's error reduction per dataset and severity (task x backbone type)
  figA2_by_backbone.pdf   heatmap, the same per dataset and backbone at the hardest point of each axis

Error is MSE for forecasting, 100 - AUROC for P12/P19 and 100 - accuracy for PAM. Only cells with five paired seeds
are used. The curves and figA1 average over three backbones per type (CORE); figA2 shows every backbone.
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

SEEDS = range(5)
BB = {"grud": "GRU-D", "grafiti": "GraFITi", "tpatchgnn": "t-PatchGNN", "mtand": "mTAND", "warpformer": "Warpformer",
      "cru": "CRU", "itransformer": "iTransformer", "patchtst": "PatchTST", "tmix": "TMix", "dlinear": "DLinear",
      "segrnn": "SegRNN"}
TYPES = [("Irregular backbones", ["grud", "grafiti", "tpatchgnn", "mtand", "warpformer", "cru"]),
         ("Regular-grid backbones", ["itransformer", "patchtst", "tmix", "dlinear", "segrnn"])]
CORE = 3  # the first three of each type are averaged in the curves
TASKS = {
    "Forecasting": ("results/sweep", {
        "activity_h1000": "Activity 1→3 s", "activity_h2000": "Activity 2→2 s", "physionet_h12": "PhysioNet 12→36 h",
        "physionet_h36": "PhysioNet 36→12 h", "ushcn_6mo": "USHCN 24→6 mo", "cgmacros": "CGMacros",
        "noaa_isd": "NOAA ISD", "vitaldb": "VitalDB"}),
    "Classification": ("results/sweep_cls", {"P12": "P12 mortality", "P19": "P19 sepsis", "PAM": "PAM activity"}),
}
METRIC = {"P12": "auroc", "P19": "auroc", "PAM": "acc"}
# key, title, x label, severities after the clean point, clean x, last severity in the training mixture
AXES = [("random_dropout", "Random dropout", "share of observations dropped", [.1, .2, .3, .4, .5, .6, .7], 0, .4),
        ("temporal_stride", "Temporal stride", "keep every k-th time step", [2, 3], 1, 2),
        ("variable_dropout", "Variable dropout", "share of variables dropped", [.2, .3, .4, .5], 0, .2)]
VANILLA, OPERA, INK, MUTED = "#eb6834", "#2a78d6", "#191919", "#666666"
CMAP = LinearSegmentedColormap.from_list("d", [VANILLA, "#f4f4f4", OPERA])
CLIP = 80
plt.rcParams.update({"font.size": 7.5, "axes.edgecolor": "#b5b5b5", "axes.linewidth": .6, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})


def load(task):
    """{(ds, bb): (vanilla, opera)} with each arm {condition: array of per-seed errors}; complete cells only."""
    root, dss = TASKS[task]
    out = {}
    for ds in dss:
        for bb in BB:
            paths = [[f"{root}/bench_{ds}_{bb}_{arm}_s{s}.json" for s in SEEDS] for arm in ("vanilla", "opera")]
            if not all(os.path.exists(p) for arm in paths for p in arm):
                continue
            arms = []
            for arm in paths:
                per = [json.load(open(p))["per_condition"] for p in arm]
                arms.append({c: np.array([100 - p[c][METRIC[ds]] if ds in METRIC else p[c]["mse"] for p in per])
                             for c in per[0]})
            out[ds, bb] = tuple(arms)
    return out


def reduction(cell, c):
    v, o = cell
    return 100 * np.mean(1 - o[c] / v[c])  # paired seeds


def curves(task, cells, path):
    fig, axs = plt.subplots(2, 3, figsize=(7, 3.7), sharey="row", sharex="col",
                            gridspec_kw=dict(width_ratios=[1.5, .9, 1.2], hspace=.34, wspace=.1))
    for r, (tname, bbs) in enumerate(TYPES):
        use = {k: v for k, v in cells.items() if k[1] in bbs[:CORE]}
        for j, (key, title, xl, sev, x0, seen) in enumerate(AXES):
            ax, xs = axs[r, j], [x0] + sev
            conds = ["identity"] + [f"{key}:{x:g}" for x in sev]
            nxt = xs[xs.index(seen) + 1]
            ax.axvspan(x0 - .06 * (xs[-1] - x0), (seen + nxt) / 2, color="#f1f1f1", lw=0, zorder=0)
            ends = []
            for a, (col, lab) in enumerate([(VANILLA, "Vanilla"), (OPERA, "OPERA")]):
                R = np.array([[c[a][k].mean() / c[0]["identity"].mean() for k in conds] for c in use.values()])
                g = np.exp(np.log(R).mean(0))
                ends.append(g[-1])
                ax.plot(xs, g, color=col, lw=2, marker="o", ms=4.2, mec="white", mew=.8, label=lab, clip_on=False,
                        zorder=3 + a)
                print(f"{task:15}{tname:24}{key:17}{lab:8} n={len(use)} " + " ".join(f"{v:.2f}" for v in g))
            for a, v in enumerate(ends):
                ax.annotate(f"×{v:.1f}" if v >= 1.95 else f"×{v:.2f}", (xs[-1], v), xytext=(5, (3, -3)[a]),
                            textcoords="offset points", va="center", fontsize=7, color=INK, annotation_clip=False)
            ax.set_yscale("log")
            ax.set_xlim(x0 - .06 * (xs[-1] - x0), xs[-1] + (.17, .42, .24)[j] * (xs[-1] - x0))
            ax.set_xticks(xs)
            ax.grid(axis="y", color="#e8e8e8", lw=.6)
            ax.set_axisbelow(True)
            ax.tick_params(length=0)
            ax.spines[["top", "right", "left"]].set_visible(False)
            if r == 0:
                ax.set_title(title, fontsize=8.5, color=INK, pad=16)
            else:
                ax.set_xlabel(xl)
        lo, hi = axs[r, 0].get_ylim()
        ticks = [t for t in (1, 1.2, 1.5, 2, 3, 5, 10, 20, 50) if t <= hi]
        ticks = ticks if hi < 6 else [t for t in ticks if t in (1, 2, 5, 10, 20, 50)]
        axs[r, 0].yaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
        axs[r, 0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"×{v:g}"))
        axs[r, 0].yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        axs[r, 0].set_ylabel("error / vanilla clean error")
        axs[r, 0].text(0, 1.05, f"{tname} ({', '.join(BB[b] for b in bbs[:CORE])})", transform=axs[r, 0].transAxes,
                       fontsize=7.5, fontweight="bold", va="bottom")
    h, l = axs[0, 0].get_legend_handles_labels()
    h.append(plt.Rectangle((0, 0), 1, 1, color="#e6e6e6"))
    fig.legend(h, l + ["severity seen in OPERA training"], loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(.5, 1.07))
    save(fig, path)


def heat(ax, M, rows, cols, rot=0, fs=5.6):
    ax.imshow(np.ma.masked_invalid(M), cmap=CMAP, vmin=-CLIP, vmax=CLIP, aspect="auto")
    for i, j in np.ndindex(M.shape):
        v = M[i, j]
        if np.isfinite(v):
            ax.text(j, i, f"{v:.0f}".replace("-0", "0"), ha="center", va="center", fontsize=fs,
                    color="white" if abs(v) > 52 else INK)
    ax.set_xticks(range(len(cols)), cols, rotation=rot, ha="center", fontsize=6)
    ax.set_yticks(range(len(rows)), rows, fontsize=6.5)
    ax.set_xticks(np.arange(-.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-.5, len(rows)), minor=True)
    ax.grid(which="minor", color="white", lw=1.2)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)


def by_dataset(data, path):
    fig, axs = plt.subplots(4, 3, figsize=(7, 5.4), gridspec_kw=dict(
        width_ratios=[7, 2, 4], height_ratios=[8, 8, 3, 3], hspace=.42, wspace=.04))
    r = 0
    for task, (_, dss) in TASKS.items():
        for tname, bbs in TYPES:
            rows = [d for d in dss if any((d, b) in data[task] for b in bbs[:CORE])]
            for j, (key, title, _, sev, _, _) in enumerate(AXES):
                M = np.array([[np.mean([reduction(data[task][d, b], f"{key}:{x:g}") for b in bbs[:CORE]
                                        if (d, b) in data[task]]) for x in sev] for d in rows])
                heat(axs[r, j], M, [dss[d] for d in rows] if j == 0 else [""] * len(rows), [f"{x:g}" for x in sev])
                if r == 0:
                    axs[r, j].set_title(title, fontsize=8, pad=16)
            axs[r, 0].text(-.5, -.62, f"{task}: {tname.lower()}", fontsize=7.5, fontweight="bold", va="bottom")
            r += 1
    save(fig, path)


def by_backbone(data, path):
    hard = [("random_dropout:0.7", "Random dropout 0.7"), ("temporal_stride:3", "Temporal stride 3"),
            ("variable_dropout:0.5", "Variable dropout 0.5")]
    fig, axs = plt.subplots(2, 6, figsize=(7, 3.3), gridspec_kw=dict(
        width_ratios=[6, 5] * 3, height_ratios=[8, 3], hspace=.08, wspace=.06))
    for r, (task, (_, dss)) in enumerate(TASKS.items()):
        for h, (c, title) in enumerate(hard):
            for t, (tname, bbs) in enumerate(TYPES):
                ax = axs[r, 2 * h + t]
                M = np.array([[reduction(data[task][d, b], c) if (d, b) in data[task] else np.nan for b in bbs]
                              for d in dss])
                heat(ax, M, list(dss.values()) if h + t == 0 else [""] * len(dss),
                     [BB[b] for b in bbs] if r else [""] * len(bbs), rot=90, fs=4.8)
                if r == 0:
                    ax.set_title("irregular" if t == 0 else "regular-grid", fontsize=6.5, color=MUTED, pad=3)
                    if t == 0:
                        ax.text(1, 1.13, title, transform=ax.transAxes, ha="center", fontsize=8)
    save(fig, path)


def save(fig, path):
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper/figures")
    a = ap.parse_args()
    data = {t: load(t) for t in TASKS}
    curves("Forecasting", data["Forecasting"], f"{a.out}/fig3_forecasting.pdf")
    curves("Classification", data["Classification"], f"{a.out}/fig4_classification.pdf")
    by_dataset(data, f"{a.out}/figA1_by_dataset.pdf")
    by_backbone(data, f"{a.out}/figA2_by_backbone.pdf")


if __name__ == "__main__":
    main()
