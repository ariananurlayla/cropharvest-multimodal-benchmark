"""Sentinel-1/2 and multimodal input visualisations for the thesis.

All figures are derived from the existing CropHarvest feature table and the
existing MDI artefacts; no model is retrained.

Outputs (figures/):
  fig_sentinel2_signatures.png   - S2 band profile, NDVI, NDRE, LSWI
  fig_sentinel1_signatures.png   - VV, VH, VV-VH and VV-VH trajectory
  fig_multimodal_cube.png        - 18 channel x 12 month class-mean cube
  fig_sensor_group_importance.png- MDI share by sensor group, global vs SEA

Usage: python scripts/sentinel_figures.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from benchmark_full import DEFAULT_CSV, TARGET_CLASS  # noqa: E402

OUTDIR = os.path.join(ROOT, "figures")
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
CLASSES = ["Rice", "Corn", "Sugarcane", "Other"]
COLORS = {"Rice": "#4477AA", "Corn": "#EE6677",
          "Sugarcane": "#228833", "Other": "#AA3377"}
S2_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A",
            "B9", "B11", "B12"]

GLOBAL_SEL = os.path.join(ROOT, "outputs", "benchmark_full_20261118_074127",
                          "feature_selection.json")
SEA_SEL = os.path.join(ROOT, "outputs", "run_20261111_125629",
                       "reports", "feature_selection.json")


def load_df():
    df = pd.read_csv(DEFAULT_CSV)
    df = df[df[TARGET_CLASS].isin(range(4))].reset_index(drop=True)
    return df


def _mean_std(df, cls, prefix):
    sub = df[df[TARGET_CLASS] == CLASSES.index(cls)]
    cols = [f"{prefix}_{m}" for m in MONTHS]
    return sub[cols].mean().to_numpy(), sub[cols].std().to_numpy()


def _ratio(df, num, den):
    out = []
    for m in MONTHS:
        a = df[f"{num}_{m}"].to_numpy(dtype=float)
        b = df[f"{den}_{m}"].to_numpy(dtype=float)
        out.append((a - b) / (a + b + 1e-6))
    return np.vstack(out).T  # rows = samples, cols = months


def _class_mean(df, cls, arr):
    mask = (df[TARGET_CLASS] == CLASSES.index(cls)).to_numpy()
    return np.nanmean(arr[mask], axis=0)


def fig_sentinel2(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    # derived monthly indices from the S2 bands
    ndre_all = _ratio(df, "B8A", "B5")
    lswi_all = _ratio(df, "B8A", "B11")

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.8))
    fig.patch.set_facecolor("white")

    # (a) spectral profile at the month of maximum mean NDVI
    ax = axes[0, 0]
    prof_x = np.arange(len(S2_BANDS))
    for cls in CLASSES:
        ndvi = _mean_std(df, cls, "NDVI")[0]
        peak = int(np.nanargmax(ndvi))
        vals = [_mean_std(df, cls, b)[0][peak] / 10000 for b in S2_BANDS]
        ax.plot(prof_x, vals, color=COLORS[cls], lw=1.7, marker="o",
                ms=3.2, label=cls)
    ax.axvspan(2.5, 6.5, color="#F2E6C9", alpha=0.55, zorder=0)
    ax.text(4.5, ax.get_ylim()[1] * 0.96, "red edge", ha="center",
            va="top", fontsize=7.2, color="#8A6D1D")
    ax.set_xticks(prof_x)
    ax.set_xticklabels(S2_BANDS, rotation=90, ha="center", fontsize=6.4)
    ax.set_ylabel("TOA reflectance (DN / $10^4$)", fontsize=8)
    ax.set_title("(a) Spectral profile at peak NDVI", fontsize=9,
                 fontweight="bold", loc="left")
    ax.grid(alpha=0.25, lw=0.5)

    # (b) NDVI and (c) NDRE
    for ax, prefix, title, ylabel in [
            (axes[0, 1], "NDVI", "(b) NDVI (monthly mean)",
             "NDVI"),
            (axes[1, 0], "NDRE", "(c) NDRE (monthly mean)",
             "NDRE")]:
        for cls in CLASSES:
            arr = (_class_mean(df, cls, ndre_all) if prefix == "NDRE"
                   else _mean_std(df, cls, "NDVI")[0])
            ax.plot(range(12), arr, color=COLORS[cls], lw=1.7,
                    marker="o", ms=2.6)
        ax.set_xticks(range(12))
        ax.set_xticklabels(MONTHS, fontsize=7.0)
        ax.set_title(title, fontsize=9, fontweight="bold", loc="left")
        ax.grid(alpha=0.25, lw=0.5)

    # (d) LSWI (water / flooding signal)
    ax = axes[1, 1]
    for cls in CLASSES:
        ax.plot(range(12), _class_mean(df, cls, lswi_all),
                color=COLORS[cls], lw=1.7, marker="o", ms=2.6)
    ax.axhline(0, color="#888888", lw=0.6, ls=":")
    ax.set_xticks(range(12))
    ax.set_xticklabels(MONTHS, fontsize=7.0)
    ax.set_ylabel("LSWI", fontsize=8)
    ax.set_title("(d) LSWI (monthly mean)", fontsize=9,
                 fontweight="bold", loc="left")
    ax.grid(alpha=0.25, lw=0.5)

    handles = [Line2D([0], [0], color=COLORS[c], lw=2.2, label=c)
               for c in CLASSES]
    fig.legend(handles=handles, loc="upper center",
               bbox_to_anchor=(0.5, 0.935), ncol=4, frameon=False,
               fontsize=8.8, handlelength=1.8, columnspacing=2.0,
               handletextpad=0.6)
    fig.suptitle("Sentinel-2 spectral and temporal signatures "
                 "(class means, n = 37,004)", fontsize=10.5, y=0.985)
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.095, top=0.840,
                        hspace=0.44, wspace=0.22)
    out = os.path.join(OUTDIR, "fig_sentinel2_signatures.png")
    os.makedirs(OUTDIR, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved -> {os.path.relpath(out, ROOT)}")


def fig_sentinel1(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    vv = {c: _mean_std(df, c, "VV")[0] for c in CLASSES}
    vh = {c: _mean_std(df, c, "VH")[0] for c in CLASSES}
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.6))
    fig.patch.set_facecolor("white")

    for ax, data, title, ylabel in [
            (axes[0, 0], vv, "(a) VV (monthly mean)", "VV (dB)"),
            (axes[0, 1], vh, "(b) VH (monthly mean)", ""),
            (axes[1, 0], {c: vv[c] - vh[c] for c in CLASSES},
             "(c) VV − VH (monthly mean)", "VV − VH (dB)")]:
        for cls in CLASSES:
            ax.plot(range(12), data[cls], color=COLORS[cls], lw=1.7,
                    marker="o", ms=2.6)
        ax.set_xticks(range(12))
        ax.set_xticklabels(MONTHS, fontsize=7.0)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.set_title(title, fontsize=9, fontweight="bold", loc="left")
        ax.grid(alpha=0.25, lw=0.5)

    # (d) distribution of the annual mean VV-VH difference
    ax = axes[1, 1]
    vv_cols = [f"VV_{m}" for m in MONTHS]
    vh_cols = [f"VH_{m}" for m in MONTHS]
    annual = []
    for cls in CLASSES:
        sub = df[df[TARGET_CLASS] == CLASSES.index(cls)]
        annual.append((sub[vv_cols].mean(axis=1)
                       - sub[vh_cols].mean(axis=1)).to_numpy())
    bp = ax.boxplot(annual, patch_artist=True, widths=0.55,
                    showfliers=False,
                    medianprops=dict(color="#222222", lw=1.2),
                    whiskerprops=dict(color="#777777", lw=0.8),
                    capprops=dict(color="#777777", lw=0.8))
    for patch, cls in zip(bp["boxes"], CLASSES):
        patch.set_facecolor(COLORS[cls])
        patch.set_alpha(0.75)
        patch.set_edgecolor("white")
    ax.set_xticks(range(1, 5))
    ax.set_xticklabels(CLASSES, fontsize=7.4)
    ax.set_ylabel("Annual mean VV − VH (dB)", fontsize=8)
    ax.set_title("(d) Annual VV − VH distribution", fontsize=9,
                 fontweight="bold", loc="left")
    ax.grid(alpha=0.25, lw=0.5)

    handles = [Line2D([0], [0], color=COLORS[c], lw=2.2, label=c)
               for c in CLASSES]
    fig.legend(handles=handles, loc="upper center",
               bbox_to_anchor=(0.5, 0.935), ncol=4, frameon=False,
               fontsize=8.8, handlelength=1.8, columnspacing=2.0,
               handletextpad=0.6)
    fig.suptitle("Sentinel-1 SAR signatures (class means, n = 37,004)",
                 fontsize=10.5, y=0.985)
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.095, top=0.840,
                        hspace=0.36, wspace=0.28)
    out = os.path.join(OUTDIR, "fig_sentinel1_signatures.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved -> {os.path.relpath(out, ROOT)}")


def fig_multimodal_cube(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = [
        ("Sentinel-2", [("B2", "B2"), ("B3", "B3"), ("B4", "B4"),
                        ("B5", "B5"), ("B6", "B6"), ("B7", "B7"),
                        ("B8", "B8"), ("B8A", "B8A"), ("B9", "B9"),
                        ("B11", "B11"), ("B12", "B12")]),
        ("Derived", [("NDVI", "NDVI")]),
        ("Sentinel-1", [("VV", "VV"), ("VH", "VH")]),
        ("ERA5", [("temperature_2m", "Temperature"),
                  ("total_precipitation", "Precipitation")]),
    ]
    rows = [(g, key, label) for g, items in groups for key, label in items]
    row_labels = []
    for gname, key, label in rows:
        if gname == "Sentinel-2":
            row_labels.append(f"S2 {label}")
        elif gname == "Derived":
            row_labels.append("S2 NDVI")
        elif gname == "Sentinel-1":
            row_labels.append(f"S1 {label}")
        else:
            row_labels.append("ERA5 temp." if key == "temperature_2m"
                              else "ERA5 precip.")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 5.5), sharey=True)
    fig.patch.set_facecolor("white")
    for ax, cls in zip(axes, ["Rice", "Sugarcane"]):
        mat = []
        for _, key, _ in rows:
            arr = _mean_std(df, cls, key)[0] if key not in (
                "NDVI") else _mean_std(df, cls, "NDVI")[0]
            sd = np.nanstd(arr)
            mat.append((arr - np.nanmean(arr)) / sd if sd > 1e-9
                       else np.zeros_like(arr))
        mat = np.asarray(mat)
        im = ax.imshow(mat, aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2,
                       interpolation="nearest")
        ax.set_xticks(range(12))
        ax.set_xticklabels(MONTHS, fontsize=6.4, rotation=45, ha="right")
        ax.set_yticks(range(len(rows)))
        if ax is axes[0]:
            ax.set_yticklabels(row_labels, fontsize=6.6)
        ax.set_title(f"{cls} (n = {int((df[TARGET_CLASS] == CLASSES.index(cls)).sum()):,})",
                     fontsize=9.5, fontweight="bold")
        # group boundaries
        start = 0
        for gname, items in groups:
            end = start + len(items)
            if start:
                ax.axhline(start - 0.5, color="#444444", lw=0.7)
            start = end
        for spine in ax.spines.values():
            spine.set_visible(False)

    cax = fig.add_axes([0.915, 0.16, 0.014, 0.68])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Row z-score", fontsize=7.5)
    cb.ax.tick_params(labelsize=6.8)
    fig.suptitle("Multimodal temporal cube: class-mean channel × month "
                 "profiles (16 channels)", fontsize=10.5, y=0.975)
    fig.text(0.5, 0.018, "SRTM elevation and slope are static across months "
             "and are omitted from this temporal view.", ha="center",
             va="bottom", fontsize=6.9, color="#555555")
    fig.subplots_adjust(left=0.235, right=0.895, bottom=0.115, top=0.865,
                        wspace=0.10)
    out = os.path.join(OUTDIR, "fig_multimodal_cube.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved -> {os.path.relpath(out, ROOT)}")


def fig_sensor_importance():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    groups = [
        ("Sentinel-2 bands", ["B2", "B3", "B4", "B5", "B6", "B7",
                              "B8", "B8A", "B9", "B11", "B12"], "#4477AA"),
        ("NDVI", ["NDVI"], "#66CCEE"),
        ("Sentinel-1 VV/VH", ["VV", "VH"], "#228833"),
        ("ERA5", ["temperature_2m", "total_precipitation"], "#EE6677"),
        ("SRTM", ["elevation", "slope"], "#CCBB44"),
    ]

    def shares(path, key=None):
        d = json.load(open(path, encoding="utf-8"))
        if key:
            d = d[key]
        scores = d["scores"]
        total = sum(scores.values())
        return [100 * sum(scores.get(c, 0) for c in ch) / total
                for _, ch, _ in groups]

    glob = shares(GLOBAL_SEL, "selection_report")
    sea = shares(SEA_SEL)
    fig, ax = plt.subplots(figsize=(6.8, 3.25))
    fig.patch.set_facecolor("white")
    ys = [1, 0]
    labels = ["Global\n(train n = 27,636)", "SEA\n(train n = 87)"]
    for y, vals in zip(ys, [glob, sea]):
        left = 0
        for (name, _, color), val in zip(groups, vals):
            ax.barh(y, val, left=left, color=color, edgecolor="white",
                    height=0.55)
            if val >= 4.5:
                tcol = ("white" if color in ("#4477AA", "#228833")
                        else "#222222")
                ax.text(left + val / 2, y, f"{val:.1f}%", ha="center",
                        va="center", fontsize=6.9, color=tcol,
                        fontweight="bold")
            left += val
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of Random-Forest MDI (%)", fontsize=8.2)
    ax.grid(axis="x", alpha=0.25, lw=0.5)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    handles = [Patch(facecolor=c, edgecolor="white", label=n)
               for n, _, c in groups]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
               fontsize=7.4, handlelength=1.2, columnspacing=1.2,
               handletextpad=0.4, bbox_to_anchor=(0.5, 0.015))
    fig.suptitle("MDI importance by sensor group: global versus SEA",
                 fontsize=10.5, y=0.97)
    fig.subplots_adjust(left=0.16, right=0.985, bottom=0.26, top=0.82)
    out = os.path.join(OUTDIR, "fig_sensor_group_importance.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved -> {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    frame = load_df()
    print(f"rows: {len(frame)}")
    fig_sentinel2(frame)
    fig_sentinel1(frame)
    fig_multimodal_cube(frame)
    fig_sensor_importance()
