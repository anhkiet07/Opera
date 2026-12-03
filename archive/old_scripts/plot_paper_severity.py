"""Paper Figure 3 and Table 3: error against observation-process severity, vanilla vs OPERA.

    python scripts/plot_paper_severity.py [--sweep results/sweep] [--fig paper/figures/fig3_severity_curve.pdf]
                                          [--csv results/aggregated/severity_main.csv]

Reads the replayed sweep (scripts/severity_sweep.py) for the main-text cells only: the three natively irregular
backbones whose vanilla baseline is strong in every setting (GRU-D, GraFITi, t-PatchGNN; selection criteria in
the paper's Appendix app:sev-selection), on the eight forecasting settings, five paired seeds each.

Three axes, matching the reporting plan: random dropout 0 -> 0.7, temporal stride 1 -> 3, variable dropout
0 -> 0.5. Stride 4 is left out (in 5 cells it is easier than stride 3). Shading marks the severities that the
OPERA training mixture contains.

Top row: error relative to the same cell's vanilla clean error, geometric mean over the 24 (setting, backbone)
cells, band = interquartile range over cells. Bottom row: OPERA's MSE reduction over vanilla, one line per
setting (mean over backbones). The CSV holds every number the figure and Table 3 use, with seed std computed on
paired seeds (vanilla s_k vs OPERA s_k, averaged over backbones within a seed).
"""
import argparse
import csv
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATASETS = ["activity_h1000", "activity_h2000", "cgmacros", "noaa_isd", "physionet_h12", "physionet_h36",
            "ushcn_6mo", "vitaldb"]
LABELS = {"activity_h1000": "Activity 1s→3s", "activity_h2000": "Activity 2s→2s", "cgmacros": "CGMacros",
          "noaa_isd": "NOAA ISD", "physionet_h12": "PhysioNet 12h→36h", "physionet_h36": "PhysioNet 36h→12h",
          "ushcn_6mo": "USHCN 24→6 mo", "vitaldb": "VitalDB"}
BACKBONES = ["grud", "grafiti", "tpatchgnn"]
SEEDS = [0, 1, 2, 3, 4]
FAMILIES = {
    "random_dropout": dict(title="Density: random dropout", xlabel="drop probability",
                           xs=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], seen_max=0.4),
    "temporal_stride": dict(title="Timing: temporal stride", xlabel="stride k", xs=[1, 2, 3], seen_max=2),
    "variable_dropout": dict(title="Variables: variable dropout", xlabel="variable drop probability",
                             xs=[0.0, 0.2, 0.3, 0.4, 0.5], seen_max=0.2),
}
START = {"random_dropout": 0.0, "temporal_stride": 1, "variable_dropout": 0.0}
VANILLA, OPERA = "#eb6834", "#2a78d6"
DS_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEEN_SHADE = "#9aa0a6"


def cond(fam, x):
    return "identity" if x == START[fam] else f"{fam}:{x:g}"


def load(sweep):
    """mse[(ds, bb, arm)] -> array (seeds, ) per condition, as {cond: np.array}."""
    out = {}
    for ds in DATASETS:
        for bb in BACKBONES:
            for arm in ("vanilla", "opera"):
                per = [json.load(open(os.path.join(sweep, f"bench_{ds}_{bb}_{arm}_s{s}.json")))["per_condition"]
                       for s in SEEDS]
                out[(ds, bb, arm)] = {c: np.array([p[c]["mse"] for p in per]) for c in per[0]}
    return out


def shade(ax, fam):
    """Shade from the first point to half-way between the last seen severity and the next one."""
    xs, hi = FAMILIES[fam]["xs"], FAMILIES[fam]["seen_max"]
    nxt = xs[xs.index(hi) + 1]
    ax.axvspan(xs[0] - (xs[1] - xs[0]) * 0.2, hi + (nxt - hi) / 2, color=SEEN_SHADE, alpha=0.13, lw=0)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.tick_params(labelsize=7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default="results/sweep")
    ap.add_argument("--fig", default="paper/figures/fig3_severity_curve.pdf")
    ap.add_argument("--csv", default="results/aggregated/severity_main.csv")
    a = ap.parse_args()
    M = load(a.sweep)
    rows = []

    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.3), gridspec_kw=dict(width_ratios=[1.6, 0.9, 1.2]))
    for j, (fam, F) in enumerate(FAMILIES.items()):
        xs = F["xs"]
        # ---- top: error relative to the cell's own vanilla clean error
        ax = axes[0][j]
        shade(ax, fam)
        for arm, col, lab in (("vanilla", VANILLA, "Vanilla"), ("opera", OPERA, "OPERA")):
            R = np.array([[M[(ds, bb, arm)][cond(fam, x)].mean() / M[(ds, bb, "vanilla")]["identity"].mean()
                           for x in xs] for ds in DATASETS for bb in BACKBONES])  # (24, len(xs))
            g = np.exp(np.log(R).mean(0))
            q1, q3 = np.percentile(R, 25, axis=0), np.percentile(R, 75, axis=0)
            ax.fill_between(xs, q1, q3, color=col, alpha=0.15, lw=0)
            ax.plot(xs, g, color=col, lw=2, marker="o", ms=3.5, markeredgecolor="white", markeredgewidth=0.7,
                    label=lab)
            for k, x in enumerate(xs):
                rows.append(dict(kind="relative_error", family=fam, severity=x, arm=arm, dataset="ALL",
                                 geo_mean=g[k], q1=q1[k], q3=q3[k], seen=x <= F["seen_max"]))
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1.0, 1.25, 1.5, 2.0, 3.0, 5.0)))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"×{v:g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(F["title"], fontsize=8.5)
        if j == 0:
            ax.set_ylabel("error / vanilla clean error", fontsize=7.5)
        ax.set_xticks(xs if fam != "random_dropout" else xs[::1])
        style(ax)
        # ---- bottom: OPERA's MSE reduction per setting
        ax = axes[1][j]
        shade(ax, fam)
        for d, ds in enumerate(DATASETS):
            per_seed = np.array([[np.mean([1 - M[(ds, bb, "opera")][cond(fam, x)][s] /
                                           M[(ds, bb, "vanilla")][cond(fam, x)][s] for bb in BACKBONES])
                                  for x in xs] for s in range(len(SEEDS))]) * 100  # (5, len(xs))
            mu, sd = per_seed.mean(0), per_seed.std(0)
            ax.plot(xs, mu, color=DS_COLORS[d], lw=1.4, marker="o", ms=2.8, label=LABELS[ds])
            for k, x in enumerate(xs):
                v = np.mean([M[(ds, bb, "vanilla")][cond(fam, x)].mean() / M[(ds, bb, "vanilla")]["identity"].mean()
                             for bb in BACKBONES])
                o = np.mean([M[(ds, bb, "opera")][cond(fam, x)].mean() / M[(ds, bb, "opera")]["identity"].mean()
                             for bb in BACKBONES])
                rows.append(dict(kind="reduction", family=fam, severity=x, arm="opera_vs_vanilla", dataset=ds,
                                 reduction_pct=mu[k], reduction_pct_seed_std=sd[k],
                                 vanilla_increase_pct=(v - 1) * 100, opera_increase_pct=(o - 1) * 100,
                                 seen=x <= F["seen_max"]))
        ax.axhline(0, color="#5f6368", lw=0.6)
        ax.set_xlabel(F["xlabel"], fontsize=7.5)
        if j == 0:
            ax.set_ylabel("OPERA MSE reduction\nover vanilla (%)", fontsize=7.5)
        ax.set_xticks(xs)
        style(ax)

    h, l = axes[0][0].get_legend_handles_labels()
    h.append(plt.Rectangle((0, 0), 1, 1, color=SEEN_SHADE, alpha=0.3))
    l.append("severities in the OPERA training mixture")
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.02))
    h2, l2 = axes[1][0].get_legend_handles_labels()
    fig.legend(h2, l2, loc="lower center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    os.makedirs(os.path.dirname(a.fig), exist_ok=True)
    fig.savefig(a.fig, bbox_inches="tight")
    fig.savefig(a.fig.replace(".pdf", ".png"), dpi=180, bbox_inches="tight")

    # clean cost, for Table 3
    for ds in DATASETS:
        c = np.mean([M[(ds, bb, "opera")]["identity"].mean() / M[(ds, bb, "vanilla")]["identity"].mean()
                     for bb in BACKBONES])
        rows.append(dict(kind="clean_change", dataset=ds, opera_increase_pct=(c - 1) * 100))
    os.makedirs(os.path.dirname(a.csv), exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.fig} (+png) and {a.csv}: {len(rows)} rows")


if __name__ == "__main__":
    main()
