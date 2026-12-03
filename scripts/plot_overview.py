"""Figures for PAPER_OVERVIEW.md (not the paper): vanilla vs OPERA over the whole 5-seed grid.

    python scripts/plot_overview.py      # -> figures/overview/*.png

Reads results/benchmark_summary.csv. Per (setting, backbone) it pairs vanilla and OPERA, takes the four protocol
shift conditions (density, timing, variables, composed), and averages over backbones within a setting. Error is
MSE for forecasting and 1 - AUROC / 1 - accuracy for classification, so lower is better everywhere.
"""
import collections
import csv
import os
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "figures", "overview")

VANILLA, OPERA = "#f47230", "#257de0"  # categorical slots 2 and 1, validated together
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
NATIVE = {"P19_hospB", "eicu_demo"}

LABEL = {
    "activity_1000ms": "Activity 1000 ms", "activity_2000ms": "Activity 2000 ms",
    "activity_3000ms": "Activity 3000 ms", "cgmacros_60min": "CGMacros 60 min",
    "noaa_isd_6h": "NOAA ISD 6 h", "physionet_12h": "PhysioNet 12 h", "physionet_24h": "PhysioNet 24 h",
    "physionet_36h": "PhysioNet 36 h", "ushcn_1mo": "USHCN 1 mo", "ushcn_6mo": "USHCN 6 mo",
    "ushcn_12mo": "USHCN 12 mo", "vitaldb_15min": "VitalDB 15 min", "P12": "P12 (AUROC)",
    "P19": "P19 (AUROC)", "PAM": "PAM (acc.)", "P19_hospB": "P19 → hospital B*", "eicu_demo": "eICU demo*",
}


def load():
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "results", "benchmark_summary.csv")))
            if r["method"] in ("vanilla", "opera") and not r["variant"]]
    cell = collections.defaultdict(dict)
    for r in rows:
        cell[(r["setting"], r["backbone"], r["method"])][r["condition"]] = float(r["primary_error_mean"])
    per = collections.defaultdict(list)
    for (s, b, m), v in cell.items():
        o = cell.get((s, b, "opera"))
        if m != "vanilla" or not o or "clean" not in v or "clean" not in o:
            continue
        shifts = [k for k in v if k != "clean" and k in o]
        if not shifts:
            continue
        per[s].append(dict(
            vdeg=st.mean(v[k] / v["clean"] - 1 for k in shifts) * 100,
            odeg=st.mean(o[k] / o["clean"] - 1 for k in shifts) * 100,
            clean=(o["clean"] / v["clean"] - 1) * 100,
            red=st.mean(1 - o[k] / v[k] for k in shifts) * 100,
        ))
    return {s: {k: st.mean(x[k] for x in L) for k in L[0]} | {"n": len(L)} for s, L in per.items()}


def style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def dumbbell(d):
    order = sorted(d, key=lambda s: d[s]["vdeg"])
    fig, ax = plt.subplots(figsize=(8, 6.4), dpi=150)
    style(ax)
    for i, s in enumerate(order):
        v, o = d[s]["vdeg"], d[s]["odeg"]
        ax.plot([v, o], [i, i], color="#bdbdbd", linewidth=2, zorder=1, solid_capstyle="round")
        ax.scatter(v, i, s=46, color=VANILLA, edgecolor="white", linewidth=1.5, zorder=3)
        ax.scatter(o, i, s=46, color=OPERA, edgecolor="white", linewidth=1.5, zorder=3)
        lo, hi = min(v, o), max(v, o)
        ax.text(hi * 1.18, i, f"{v:,.0f}% → {o:,.0f}%", va="center", fontsize=8, color=INK2)
    ax.set_yticks(range(len(order)), [LABEL.get(s, s) for s in order], fontsize=9, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(3, 40000)
    ax.set_xticks([3, 10, 30, 100, 300, 1000, 3000, 10000], ["3%", "10%", "30%", "100%", "300%", "1,000%",
                                                             "3,000%", "10,000%"])
    ax.set_xlabel("Mức tăng error dưới shift so với clean của chính mô hình (thang log)", fontsize=9, color=INK2)
    ax.set_title("OPERA kéo độ suy giảm xuống ở 15/17 setting", loc="left", fontsize=12, color=INK,
                 fontweight="bold", pad=22)
    ax.text(0, 1.015, "Trung bình qua backbone, 4 điều kiện shift (density, timing, variables, composed); "
            "* = native shift", transform=ax.transAxes, fontsize=8.5, color=INK2)
    ax.scatter([], [], s=46, color=VANILLA, label="vanilla")
    ax.scatter([], [], s=46, color=OPERA, label="OPERA")
    ax.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "degradation_dumbbell.png"), facecolor="white")
    plt.close(fig)


def tradeoff(d):
    order = sorted(d, key=lambda s: d[s]["red"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 6.2), dpi=150, sharey=True,
                                 gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.08})
    y = range(len(order))
    for ax, key, title, xlab in (
            (a1, "red", "Error dưới shift giảm bao nhiêu", "OPERA giảm error so với vanilla (%), cao = tốt"),
            (a2, "clean", "Cái giá trên clean", "clean error OPERA so với vanilla (%), thấp = tốt")):
        style(ax)
        vals = [d[s][key] for s in order]
        good = [(x > 0) if key == "red" else (x <= 0) for x in vals]
        ax.barh(y, vals, height=0.62, color=[OPERA if g else VANILLA for g in good], edgecolor="white",
                linewidth=1)
        ax.axvline(0, color=INK2, linewidth=0.8)
        for i, x in enumerate(vals):
            ax.text(x + (1 if x >= 0 else -1) * (1.2 if key == "red" else 0.4), i, f"{x:+.1f}%", va="center",
                    ha="left" if x >= 0 else "right", fontsize=7.5, color=INK2)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK, fontweight="bold")
        ax.set_xlabel(xlab, fontsize=8.5, color=INK2)
    a1.set_xlim(-22, 85)
    a2.set_xlim(-9, 20)
    a1.set_yticks(list(y), [LABEL.get(s, s) for s in order], fontsize=9, color=INK)
    fig.text(0.01, 0.005, "Xanh = có lợi cho OPERA, cam = bất lợi. Trung bình thô qua backbone; "
             "NOAA ISD bị kéo bởi các backbone regular-grid. * = native shift.", fontsize=8, color=INK2)
    fig.subplots_adjust(left=0.17, right=0.98, top=0.93, bottom=0.12)
    fig.savefig(os.path.join(OUT, "gain_vs_clean_cost.png"), facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    data = load()
    dumbbell(data)
    tradeoff(data)
    print("wrote", OUT)
