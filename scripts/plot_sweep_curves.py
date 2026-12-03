"""Severity-sweep curves in the style of Figures 2.3 and 2.4 of analysis/03_tong_ket.ipynb, from the current runs.

    python scripts/plot_sweep_curves.py [--sweep results/sweep] [--raw results/raw] [--out analysis/figures]

Writes (png + pdf)
  hinh_2_3_theo_backbone_moi   one row per backbone, pooling its datasets
  hinh_2_4_theo_dataset_moi    one row per dataset, pooling the natively irregular backbones

Reference = MSE of the clean vanilla model (same dataset, backbone, seed); 0 = as good as that, negative = worse.
Seeds are averaged within a dataset x backbone cell, then cells are pooled with the geometric mean of the MSE ratio.
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NAME = {"noaa_isd": "NOAA ISD 24h→6h", "vitaldb": "VitalDB 60→15min", "activity_h1000": "Activity 1s→3s",
        "activity_h2000": "Activity 2s→2s", "cgmacros": "CGMacros 180→60min", "physionet_h12": "PhysioNet 12h→36h",
        "physionet_h36": "PhysioNet 36h→12h", "ushcn_6mo": "USHCN 24→6 tháng"}
NATIVE = {"grud": "GRU-D", "mtand": "mTAND", "warpformer": "Warpformer", "tpatchgnn": "t-PatchGNN",
          "grafiti": "GraFITi", "cru": "CRU"}
NONNAT = {"itransformer": "iTransformer", "patchtst": "PatchTST", "tmix": "TMix", "dlinear": "DLinear",
          "segrnn": "SegRNN"}
BB = {**NATIVE, **NONNAT}
FAM = {"random_dropout": "density (xóa ngẫu nhiên)", "temporal_stride": "timing (giữ 1/k mốc)",
       "variable_dropout": "variables (xóa biến)", "composed": "composed (stride 3 + xóa nhóm biến)"}
XL = {"random_dropout": "tỉ lệ lần đo bị xóa", "temporal_stride": "giữ 1 trong k mốc",
      "variable_dropout": "tỉ lệ biến bị xóa", "composed": "stride 3 + tỉ lệ nhóm biến bị xóa"}
SEEN = {"random_dropout": 0.4, "temporal_stride": 2.0, "variable_dropout": 0.2, "composed": None}  # training mixture
PV, PO = "#c2410c", "#1d4ed8"
HALO = [pe.withStroke(linewidth=2.2, foreground="white")]  # keeps numbers readable on top of lines
RUN = re.compile(r"bench_(.+)_([a-z]+)_(opera|vanilla)_s(\d+)$")
CELL = ["dataset", "backbone", "seed"]


def parse(c):
    """condition key -> [(shift family, severity)]; the clean point and stride 3 belong to several curves"""
    if c == "identity":
        return [("random_dropout", 0.0), ("temporal_stride", 1.0), ("variable_dropout", 0.0), ("composed", -1.0)]
    if c == "temporal_stride:3":
        return [("temporal_stride", 3.0), ("composed", 0.0)]
    if c.startswith("temporal_stride:3+"):
        return [("composed", float(c.split(":")[-1]))]
    f, v = c.split(":")
    return [(f, float(v))]


def load(sweep, raw):
    rows, checked, worst = [], 0, 0.0
    for f in sorted(Path(sweep).glob("bench_*.json")):
        m = RUN.match(f.stem)
        if not m or m[1] not in NAME or m[2] not in BB:
            continue
        pc = json.loads(f.read_text())["per_condition"]
        main = json.loads((Path(raw) / f.stem / "results.json").read_text())["per_condition"]
        for c in set(pc) & set(main):  # the sweep must reproduce the run's own evaluation
            checked, worst = checked + 1, max(worst, abs(pc[c]["mse"] / main[c]["mse"] - 1))
        for c, v in pc.items():
            rows += [(m[1], m[2], m[3], int(m[4]), fam, s, v["mse"]) for fam, s in parse(c)]
    d = pd.DataFrame(rows, columns=["dataset", "backbone", "method", "seed", "family", "severity", "mse"])
    p = d.pivot_table(index=CELL + ["family", "severity"], columns="method", values="mse").dropna().reset_index()
    clean = p[p.family.eq("random_dropout") & p.severity.eq(0)].set_index(CELL).vanilla.rename("ref")
    p = p.join(clean, on=CELL)
    p["v"], p["o"] = p.vanilla / p.ref, p.opera / p.ref
    print(f"{len(d.drop_duplicates(CELL + ['method']))} run; khớp results/raw ở {checked} điểm, lệch lớn nhất {worst:.1e}")
    n = p.groupby(["dataset", "backbone"]).seed.nunique()
    print("Ô chưa đủ 5 cặp seed:", {f"{a}/{b}": int(k) for (a, b), k in n[n < 5].items()})
    return p.groupby(["dataset", "backbone", "family", "severity"])[["v", "o"]].mean().reset_index()


def gmean(x):
    return float(np.exp(np.log(x).mean()))


def pct(v):
    return (f"{v:+.1f}%" if abs(v) < 10 else f"{v:+.0f}%").replace("-", "−")


def tick(fam, x):
    if fam == "composed":
        return "sạch" if x == -1 else "s3" if x == 0 else f"{x:g}"
    if fam == "temporal_stride":
        return "sạch" if x == 1 else f"k={x:g}"
    return "sạch" if x == 0 else f"{x:g}"


def curve_grid(groups, path, row_h=3.0):
    fig, axes = plt.subplots(len(groups), 4, figsize=(22, row_h * len(groups)), squeeze=False,
                             gridspec_kw={"width_ratios": [1.35, .75, 1, 1.15]})
    for i, (lab, d0) in enumerate(groups):
        for j, fam in enumerate(FAM):
            ax = axes[i, j]
            q = d0[d0.family.eq(fam)].groupby("severity").agg(v=("v", gmean), o=("o", gmean)).sort_index()
            lv, pos = list(q.index), range(len(q))
            vv, oo = -100 * (q.v.values - 1), -100 * (q.o.values - 1)
            if SEEN[fam] is not None:
                ax.axvspan(-.4, lv.index(SEEN[fam]) + .3, color="#f3f4f6", zorder=0)
            ax.axhline(0, color="#111827", lw=.9, zorder=1)
            ax.fill_between(pos, vv, oo, color="#fde68a", alpha=.5, lw=0, zorder=1)
            ax.plot(pos, vv, "--o", color=PV, lw=1.6, ms=4, zorder=3)
            ax.plot(pos, oo, "-o", color=PO, lw=2, ms=4, zorder=4)
            for p, x, y in zip(pos, vv, oo):
                ax.annotate(pct(y), (p, y), xytext=(0, 5), textcoords="offset points", ha="center", va="bottom",
                            fontsize=7.3, color=PO, fontweight="bold", path_effects=HALO, zorder=6)
                ax.annotate(pct(x) if p else "0%", (p, x), xytext=(0, -6), textcoords="offset points", ha="center",
                            va="top", fontsize=7.3, color=PV, fontweight="bold", path_effects=HALO, zorder=6)
            lo, hi = min(vv.min(), oo.min()), max(vv.max(), oo.max(), 0)
            span = max(1, hi - lo)
            ax.set_ylim(lo - .3 * span, hi + .3 * span)
            ax.set_xlim(-.45, len(lv) - .55)
            ax.set_xticks(list(pos), [tick(fam, x) for x in lv], fontsize=8)
            ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=4))
            ax.yaxis.set_major_formatter(lambda y, _: f"{y:+.0f}%".replace("-", "−") if y else "0")
            ax.tick_params(axis="y", labelsize=7.5)
            if i == 0:
                ax.set_title(FAM[fam], fontweight="bold", fontsize=11)
            if j == 0:
                ax.set_ylabel(lab, fontsize=10.5, fontweight="bold")
            if i == len(groups) - 1:
                ax.set_xlabel(XL[fam], fontsize=9)
    fig.legend(handles=[plt.Line2D([], [], color=PV, ls="--", marker="o", ms=4, label="Vanilla (số cam, dưới)"),
                        plt.Line2D([], [], color=PO, marker="o", ms=4, label="OPERA (số xanh, trên)"),
                        plt.Rectangle((0, 0), 1, 1, color="#f3f4f6", label="đã thấy khi train")],
               loc="upper center", ncol=3, bbox_to_anchor=(.5, 1.0), frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 1 - .5 / (row_h * len(groups))))
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("->", f"{path}.png / .pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default="results/sweep")
    ap.add_argument("--raw", default="results/raw")
    ap.add_argument("--out", default="analysis/figures")
    a = ap.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    c = load(a.sweep, a.raw)
    by_bb = [(f"{BB[b]}\n{d.dataset.nunique()} dataset · {'native' if b in NATIVE else 'non-native'}", d)
             for b in BB if len(d := c[c.backbone.eq(b)])]
    nat = c[c.backbone.isin(list(NATIVE))]
    by_ds = [(f"{NAME[s]}\n{d.backbone.nunique()} native bb", d) for s in NAME if len(d := nat[nat.dataset.eq(s)])]
    curve_grid(by_bb, f"{a.out}/hinh_2_3_theo_backbone_moi")
    curve_grid(by_ds, f"{a.out}/hinh_2_4_theo_dataset_moi")
    for lab, d in by_bb + by_ds:
        h = [d[d.family.eq(f) & d.severity.eq(d[d.family.eq(f)].severity.max())] for f in FAM]
        print(f"{lab.splitlines()[0]:20s}", " | ".join(f"{100 - 100 * gmean(x.v):7.0f} -> {100 - 100 * gmean(x.o):6.0f}" for x in h))


if __name__ == "__main__":
    main()
