"""Publication-ready thesis figures (300 DPI, colourblind-safe Paul Tol
palette, consistent styling) for the benchmark results and the five key
findings of FINAL_EXPERIMENT_SUMMARY.md Section 5.

Outputs (figures/):
  fig_benchmark_accuracy_f1.png   - global + SEA accuracy/F1 heatmaps
  fig_pruning_vs_variance.png     - pruning gains vs variance9 collapse
  fig_mdi_global_vs_sea.png       - MDI rankings global vs SEA (SHAP rho)
  fig_cnn_progression.png         - CNN accuracy/F1 progression to 2D CNN
  fig_regional_breakdown.png      - regional accuracy vs macro-F1

Usage: python scripts/thesis_figures.py
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUTDIR = os.path.join(ROOT, "figures")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "axes.edgecolor": "#888888", "figure.facecolor": "white",
    "savefig.facecolor": "white", "axes.spines.top": False,
    "axes.spines.right": False})

MODELS = ["LightGBM", "XGBoost", "RandomForest", "ExtraTrees",
          "TemporalCNN1D", "SpectralTemporalCNN2D"]
MODEL_COLORS = {"LightGBM": "#4477AA", "XGBoost": "#88CCEE",
                "RandomForest": "#228833", "ExtraTrees": "#DDCC77",
                "TemporalCNN1D": "#EE6677",
                "SpectralTemporalCNN2D": "#AA4499"}
FE_ORDER = ["baseline", "mdi9", "variance9", "indices", "sar", "collapse",
            "cnn2d"]
FE_LABELS = {"baseline": "baseline (216)", "mdi9": "mdi9 (108)",
             "variance9": "variance9 (108)", "indices": "indices (264)",
             "sar": "sar (248)", "collapse": "collapse (72)",
             "cnn2d": "cnn2d (216, 2D)"}
ACC_C = "#9AA0A6"   # accuracy bars
F1_C = "#4477AA"    # macro-F1 bars


def _save(fig, name):
    out = os.path.join(OUTDIR, name)
    os.makedirs(OUTDIR, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved -> {os.path.relpath(out, ROOT)}")


def load_global_matrix():
    with open(os.path.join(ROOT, "reports", "benchmark_full_results.json"),
              encoding="utf-8") as f:
        R = json.load(f)
    matrix = {}
    for fe in FE_ORDER:
        matrix[fe] = {}
        for model_name, v in R["results"][fe].items():
            g = v.get("global") or {}
            if g:
                matrix[fe][model_name] = (g["accuracy_pct"],
                                          g["macro_f1_pct"])
    return matrix


# SEA subset numbers from docs/FEATURE_ENGINEERING_RESULTS.md +
# reports/FE_BEFORE_AFTER.md (runs 20261028_034959 / 20261111_125629).
SEA_ACC = {  # model: (acc BEFORE 216, acc AFTER 108)
    "LightGBM": (93.33, 96.67), "XGBoost": (93.33, 96.67),
    "RandomForest": (96.67, 96.67), "ExtraTrees": (96.67, 96.67),
    "TemporalCNN1D": (86.67, 90.00)}
SEA_F1 = {  # model: (F1 BEFORE, F1 AFTER)
    "LightGBM": (65.38, 89.09), "XGBoost": (73.21, 89.09),
    "RandomForest": (89.09, 89.09), "ExtraTrees": (89.09, 89.09),
    "TemporalCNN1D": (76.00, 80.39)}

SEA_MDI = {  # channel: share %, docs/FEATURE_ENGINEERING_RESULTS.md section 3.1
    "NDVI": 12.1, "B8A": 10.1, "B7": 9.7, "B8": 9.5, "B6": 8.8,
    "VH": 6.7, "B11": 5.8, "elevation": 4.5, "B5": 4.4, "B4": 4.1,
    "B12": 3.8, "temperature_2m": 3.6, "VV": 3.5, "total_precipitation": 3.4,
    "B3": 3.1, "B9": 2.9, "B2": 2.6, "slope": 1.3}

GROUP_COLORS = {
    "NDVI": "#228833", "B5": "#4477AA", "B6": "#4477AA", "B7": "#4477AA",
    "B8A": "#4477AA", "B8": "#88CCEE", "B2": "#CCBB44", "B3": "#CCBB44",
    "B4": "#CCBB44", "B11": "#AA4499", "B12": "#AA4499", "B9": "#999999",
    "VV": "#EE6677", "VH": "#EE6677",
    "temperature_2m": "#E69F00", "total_precipitation": "#E69F00",
    "elevation": "#882255", "slope": "#882255"}
GROUP_LEGEND = [("NDVI (veg. index)", "#228833"), ("red-edge B5-B8A", "#4477AA"),
                ("NIR B8", "#88CCEE"), ("visible B2-B4", "#CCBB44"),
                ("SWIR B11/B12", "#AA4499"), ("B9 (water vapour)", "#999999"),
                ("SAR VV/VH", "#EE6677"), ("climate (ERA5)", "#E69F00"),
                ("terrain (SRTM)", "#882255")]


def fig_benchmark_accuracy_f1():
    M = load_global_matrix()
    sea_models = [m for m in MODELS[:5]]
    sea_rows = {("baseline (216)", "BEFORE"): {m: SEA_ACC[m][0] for m in sea_models},
                ("mdi9 (108)", "AFTER"): {m: SEA_ACC[m][1] for m in sea_models}}
    sea_f1 = {("baseline (216)", "BEFORE"): {m: SEA_F1[m][0] for m in sea_models},
              ("mdi9 (108)", "AFTER"): {m: SEA_F1[m][1] for m in sea_models}}

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.4))
    # global panels
    for col, (metric, lo, hi, fmt) in enumerate([("accuracy", 84, 94, ".1f"),
                                                 ("macro-F1", 40, 76, ".1f")]):
        ax = axes[0, col]
        idx = 0 if metric == "accuracy" else 1
        vals = np.full((len(FE_ORDER), len(MODELS)), np.nan)
        txt = np.full_like(vals, "", dtype=object)
        for i, fe in enumerate(FE_ORDER):
            for j, m in enumerate(MODELS):
                if m in M[fe]:
                    vals[i, j] = M[fe][m][idx]
                    txt[i, j] = f"{M[fe][m][idx]:.1f}"
        im = ax.imshow(vals, cmap="YlGnBu", vmin=lo, vmax=hi, aspect="auto")
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels([m.replace("SpectralTemporal", "SpecTemp")
                            for m in MODELS], rotation=28, ha="right", fontsize=7.5)
        ax.set_yticks(range(len(FE_ORDER)))
        ax.set_yticklabels([FE_LABELS[f] for f in FE_ORDER], fontsize=8)
        for i in range(len(FE_ORDER)):
            for j in range(len(MODELS)):
                if txt[i, j]:
                    ax.text(j, i, txt[i, j], ha="center", va="center",
                            fontsize=7.6, color="white" if vals[i, j] > (lo + hi) / 2 else "#1a1a1a")
                else:
                    ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1,
                                               fc="#EDEDED", ec="none", zorder=0))
                    ax.text(j, i, "N/A", ha="center", va="center", fontsize=7,
                            color="#999999")
        ax.set_title(f"Global test (n = 3,034): {'Accuracy' if idx == 0 else 'Active-class Macro-F1'} (%)",
                     fontsize=9.5)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    # SEA panels
    for col, (metric, rows, lo, hi) in enumerate([("accuracy", sea_rows, 84, 98),
                                                  ("macro-F1", sea_f1, 60, 92)]):
        ax = axes[1, col]
        row_names = list(rows)
        vals = np.full((2, len(MODELS)), np.nan)
        for i, rn in enumerate(row_names):
            for j, m in enumerate(MODELS):
                if m in rows[rn]:
                    vals[i, j] = rows[rn][m]
        im = ax.imshow(vals, cmap="YlGnBu", vmin=lo, vmax=hi, aspect="auto")
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels([m.replace("SpectralTemporal", "SpecTemp")
                            for m in MODELS], rotation=28, ha="right", fontsize=7.5)
        ax.set_yticks(range(2))
        ax.set_yticklabels([f"{rn}  ({tag})" for rn, tag in row_names], fontsize=8)
        for i, rn in enumerate(row_names):
            for j, m in enumerate(MODELS):
                if m in rows[rn]:
                    ax.text(j, i, f"{rows[rn][m]:.1f}", ha="center",
                            va="center", fontsize=8,
                            color="white" if rows[rn][m] > (lo + hi) / 2 else "#1a1a1a")
                else:
                    ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1,
                                               fc="#EDEDED", ec="none", zorder=0))
                    ax.text(j, i, "N/A", ha="center", va="center",
                            fontsize=7, color="#999999")
        ax.set_title(f"SEA test (n = 30): "
                     f"{'Accuracy' if col == 0 else 'Macro-F1'} (%)",
                     fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig.suptitle("Benchmark comparison - all feature-engineering variants x "
                 "model suite (seed 42, spatial-group split)", fontsize=11.5,
                 y=0.99)
    fig.subplots_adjust(left=0.055, right=0.96, top=0.86, bottom=0.07,
                        wspace=0.42, hspace=0.62)
    _save(fig, "fig_benchmark_accuracy_f1.png")


def fig_pruning_vs_variance():
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 5.2),
                             gridspec_kw={"wspace": 0.38})
    ms = list(SEA_ACC)
    y = np.arange(len(ms))
    name_map = {"RandomForest": "Random Forest", "ExtraTrees": "Extra Trees",
                "TemporalCNN1D": "Temporal CNN 1D"}
    model_labels = [name_map.get(m, m) for m in ms]

    # left: SEA before/after pruning (dumbbell)
    ax = axes[0]
    for yi, m in zip(y, ms):
        b, a = SEA_ACC[m]
        ax.plot([b, a], [yi, yi], color="#BBBBBB", lw=2.0, zorder=1)
        ax.scatter(b, yi, s=55, color=ACC_C, edgecolor="white", zorder=2)
        ax.scatter(a, yi, s=55, color=F1_C, edgecolor="white", zorder=3)
        d = a - b
        ax.text(max(a, b) + 0.35, yi, f"{d:+.2f}", va="center",
                fontsize=9.0,
                color="#1a5e2a" if abs(d) > 0.01 else "#777777",
                fontweight="bold" if abs(d) > 0.01 else "normal")
    ax.set_yticks(y)
    ax.set_yticklabels(model_labels, fontsize=9.8)
    ax.invert_yaxis()
    ax.set_xlim(84, 100)
    ax.set_xticks([84, 88, 92, 96, 100])
    ax.set_xlabel("Accuracy (%)", fontsize=9.8)
    ax.tick_params(axis="x", labelsize=9.2)
    ax.grid(axis="x", color="#DDDDDD", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("SEA subset (n = 126; train = 87)", fontsize=10.8,
                 fontweight="bold", pad=30)
    ax.text(0.5, 1.015,
            "MDI pruning: XGBoost/LightGBM +3.34 pp · CNN 1D +3.33 pp\n"
            "Random Forest/Extra Trees unchanged", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=8.8, style="italic",
            color="#444444")

    # right: global F1 baseline vs mdi9 vs variance9 (dot plot)
    ax = axes[1]
    M = load_global_matrix()
    fe3 = ["baseline", "mdi9", "variance9"]
    markers = {"baseline": "o", "mdi9": "s", "variance9": "^"}
    colors = {"baseline": ACC_C, "mdi9": F1_C, "variance9": "#EE6677"}
    offsets = {"baseline": 0.18, "mdi9": 0.0, "variance9": -0.18}
    for yi, m in zip(y, ms):
        for f in fe3:
            v = M[f][m][1]
            ax.scatter(v, yi + offsets[f], marker=markers[f], s=55,
                       color=colors[f], edgecolor="white", zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(model_labels, fontsize=9.8)
    ax.set_ylim(-0.6, 4.7)
    ax.invert_yaxis()
    ax.set_xlim(20, 75)
    ax.set_xticks([20, 30, 40, 50, 60, 70])
    ax.set_xlabel("Active-class macro-F1 (%)", fontsize=9.8)
    ax.tick_params(axis="x", labelsize=9.2)
    ax.grid(axis="x", color="#DDDDDD", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    et_i = ms.index("ExtraTrees")
    ax.annotate("Extra Trees, variance9:\n60.08 → 43.70 (−16.38 pp)",
                xy=(43.70, et_i - 0.18), xytext=(22.5, 4.35),
                fontsize=8.8, color="#b02418", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#b02418", lw=1.0,
                                shrinkA=2, shrinkB=2))
    ax.set_title("Global (n = 37,004; train = 27,636)", fontsize=10.8,
                 fontweight="bold", pad=30)
    ax.text(0.5, 1.015,
            "variance ≠ importance: tree F1 collapses\n"
            "CNN remains stable (64.71% F1)", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=8.8, style="italic",
            color="#444444")

    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", linestyle="", color="w",
               markerfacecolor=ACC_C, markeredgecolor="white", markersize=8,
               label="SEA: before (216)"),
        Line2D([0], [0], marker="o", linestyle="", color="w",
               markerfacecolor=F1_C, markeredgecolor="white", markersize=8,
               label="SEA: after MDI (108)"),
        Line2D([0], [0], marker="o", linestyle="", color="w",
               markerfacecolor=ACC_C, markeredgecolor="white", markersize=8,
               label="Global: baseline (216)"),
        Line2D([0], [0], marker="s", linestyle="", color="w",
               markerfacecolor=F1_C, markeredgecolor="white", markersize=8,
               label="Global: mdi9 (108)"),
        Line2D([0], [0], marker="^", linestyle="", color="w",
               markerfacecolor="#EE6677", markeredgecolor="white",
               markersize=8, label="Global: variance9 (108)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
               fontsize=8.6, columnspacing=1.2, handletextpad=0.4,
               bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("Feature selection: MDI pruning versus variance-based selection",
                 fontsize=12, y=0.985)
    fig.subplots_adjust(left=0.12, right=0.985, top=0.78, bottom=0.22)
    _save(fig, "fig_pruning_vs_variance.png")


def _load_global_mdi():
    with open(os.path.join(ROOT, "reports", "feature_selection_global.json"),
              encoding="utf-8") as f:
        R = json.load(f)
    return {c: 100 * v for c, v in
            R["selection_report"]["scores"].items()}


MDI_LABELS = {
    "NDVI": "NDVI",
    "B8A": "B8A (red-edge)", "B7": "B7 (red-edge)", "B8": "B8 (NIR)",
    "B6": "B6 (red-edge)", "VH": "VH (SAR)", "B11": "B11 (SWIR)",
    "elevation": "Elevation (SRTM)", "B5": "B5 (red-edge)",
    "B4": "B4 (visible)", "B12": "B12 (SWIR)",
    "temperature_2m": "Temperature (ERA5)", "VV": "VV (SAR)",
    "total_precipitation": "Precipitation (ERA5)", "B3": "B3 (visible)",
    "B9": "B9 (water vapour)", "B2": "B2 (visible)", "slope": "Slope (SRTM)",
}


def fig_mdi_global_vs_sea():
    global_mdi = _load_global_mdi()
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 7.0),
                             gridspec_kw={"wspace": 0.55})
    panels = [
        (axes[0], SEA_MDI, "SEA subset (n = 126; train = 87)",
         "red-edge B5–B8A 33.0% · NDVI 12.1%\n"
         "VH 6.7% (≈2× VV) · SHAP ρ = 0.979"),
        (axes[1], global_mdi, "Global (n = 37,004; train = 27,636)",
         "climate + terrain 41.5%\nspectral/SAR bands 3.3–5.2%"),
    ]
    xmax = 16.0
    for ax, scores, title, note in panels:
        items = sorted(scores.items(), key=lambda kv: -kv[1])
        names = [MDI_LABELS.get(c, c) for c, _ in items]
        vals = [v for _, v in items]
        colors = [GROUP_COLORS[c] for c, _ in items]
        y = np.arange(len(vals))
        ax.barh(y, vals, color=colors, height=0.66,
                edgecolor="white", linewidth=0.5)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=10.0)
        ax.invert_yaxis()
        ax.set_xlim(0, xmax)
        ax.set_xticks(np.arange(0, xmax + 1, 4))
        ax.tick_params(axis="x", labelsize=9)
        ax.grid(axis="x", color="#DDDDDD", linewidth=0.6)
        ax.set_axisbelow(True)
        for yi, v in zip(y, vals):
            ax.text(v + 0.18, yi, f"{v:.1f}", va="center", ha="left",
                    fontsize=9.2, color="#333333")
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=30)
        ax.text(0.5, 1.015, note, transform=ax.transAxes, ha="center",
                va="bottom", fontsize=9.0, style="italic", color="#444444")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.text(0.5, 0.145, "Random-Forest MDI share (%)",
             ha="center", fontsize=10.8)
    fig.text(0.5, 0.118, "400 trees, trained on the training split only",
             ha="center", fontsize=9.2, color="#555555")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c)
               for _, c in GROUP_LEGEND]
    fig.legend(handles, [n for n, _ in GROUP_LEGEND], loc="lower center",
               ncol=4, frameon=False, fontsize=9.0, columnspacing=1.0,
               handlelength=1.0, handletextpad=0.4,
               bbox_to_anchor=(0.5, 0.002))
    fig.suptitle("Random-Forest MDI feature importance: SEA versus global",
                 fontsize=13, y=0.985)
    fig.subplots_adjust(left=0.18, right=0.985, top=0.80, bottom=0.24)
    _save(fig, "fig_mdi_global_vs_sea.png")


def fig_cnn_progression():
    steps = ["1D CNN\n(216)", "mdi9\n(108)", "indices\n(264)",
             "sar\n(248)", "2D CNN\n(216, 2D)"]
    f1 = [64.29, 68.44, 72.55, 72.90, 73.36]
    acc = [91.27, 91.63, 89.32, 91.73, 92.78]
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 5.0))
    for ax, vals, ylab, title, color, ylims in [
            (axes[0], f1, "Active-class Macro-F1 (%)",
             "Macro-F1: feature gains, then 2D kernels",
             F1_C, (62.5, 76.5)),
            (axes[1], acc, "Accuracy (%)",
             "Accuracy: indices dip due to 40-epoch overfit",
             ACC_C, (87.0, 95.2))]:
        x = np.arange(len(steps))
        ax.plot(x, vals, "-o", color=color, lw=2, ms=5.5, zorder=3)
        for xi, v in zip(x, vals):
            ax.annotate(f"{v:.2f}", (xi, v), xytext=(0, 7),
                        textcoords="offset points", ha="center",
                        fontsize=8.2, fontweight="bold", color="#1a1a1a")
        ax.set_xticks(x)
        ax.set_xticklabels(steps, fontsize=8.2)
        ax.set_ylabel(ylab, fontsize=8.6)
        ax.set_title(title, fontsize=9.5, pad=6)
        ax.set_xlim(-0.20, 4.30)
        ax.set_ylim(*ylims)
        if ax is axes[0]:
            ax.annotate("indices F1: +8.26 pp\n(vs 1D baseline)",
                        xy=(2, 72.55),
                        xytext=(2.60, 69.5), fontsize=7.2,
                        color="#b02418", ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.25", fc="white",
                                  ec="#E6B8B2", lw=0.6, alpha=0.95),
                        arrowprops=dict(arrowstyle="->", color="#b02418",
                                        lw=1.0))
            ax.annotate("sar F1: +8.61 pp\n(vs 1D baseline)",
                        xy=(3, 72.90),
                        xytext=(3.30, 71.1), fontsize=7.2, color="#1a5e2a",
                        ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.25", fc="white",
                                  ec="#B7D8BE", lw=0.6, alpha=0.95),
                        arrowprops=dict(arrowstyle="->", color="#1a5e2a",
                                        lw=1.0))
        else:
            ax.annotate("2D CNN: +1.51 pp acc\n(vs 1D baseline)",
                        xy=(4, 92.78), xytext=(3.30, 89.8), fontsize=7.2,
                        color="#5b2a86", ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.25", fc="white",
                                  ec="#C9B8DA", lw=0.6, alpha=0.95),
                        arrowprops=dict(arrowstyle="->", color="#5b2a86",
                                        lw=1.0))
    fig.suptitle("CNN progression on the full dataset: 1D to 2D "
                 "spectral-temporal (30 executed runs)", fontsize=10.8,
                 y=0.975)
    fig.subplots_adjust(left=0.090, right=0.985, bottom=0.190, top=0.875,
                        wspace=0.22)
    _save(fig, "fig_cnn_progression.png")


def fig_regional_breakdown():
    from matplotlib.patches import Patch

    with open(os.path.join(ROOT, "reports", "benchmark_full_results.json"),
              encoding="utf-8") as f:
        R = json.load(f)
    base = R["results"]["baseline"]
    regions = [("africa", "Africa (n = 1,229)"),
               ("americas", "Americas (n = 487)"),
               ("asia", "Asia (n = 136)"),
               ("other", "Other (n = 1,180)")]
    models = [m for m in MODELS[:5] if m in base]
    x = np.arange(len(models))
    width = 0.36

    fig, axes = plt.subplots(2, 2, figsize=(6.9, 5.9), sharey=True)
    axes = axes.ravel()
    for ax, (region, title) in zip(axes, regions):
        acc = [base[m]["regions"][region]["accuracy_pct"] for m in models]
        f1 = [base[m]["regions"][region]["macro_f1_pct"] for m in models]
        ax.bar(x - width / 2, acc, width, color=ACC_C,
               edgecolor="white", linewidth=0.5, zorder=2)
        f1_colors = ["#EE6677" if m == "TemporalCNN1D" else F1_C
                     for m in models]
        ax.bar(x + width / 2, f1, width, color=f1_colors,
               edgecolor="white", linewidth=0.5, zorder=2)
        for xi, value in zip(x, acc):
            ax.text(xi - width / 2, value + 1.6, f"{value:.2f}",
                    ha="center", va="bottom", rotation=90,
                    fontsize=7.2, color="#222222")
        for xi, value in zip(x, f1):
            ax.text(xi + width / 2, value + 1.6, f"{value:.2f}",
                    ha="center", va="bottom", rotation=90,
                    fontsize=7.2, color="#222222")
        ax.set_xticks(x)
        ax.set_xticklabels(["LGBM", "XGB", "RF", "ET", "CNN 1D"],
                           fontsize=8.2)
        ax.set_ylim(0, 120)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.tick_params(axis="y", labelsize=8.2)
        ax.set_title(title, fontsize=9.8, pad=12)
        ax.grid(axis="y", alpha=0.25, lw=0.5)
        ax.set_axisbelow(True)
        ax.margins(x=0.02)

    for ax in (axes[0], axes[2]):
        ax.set_ylabel("Score (%)", fontsize=8.8)

    handles = [
        Patch(facecolor=ACC_C, edgecolor="white", label="Accuracy"),
        Patch(facecolor=F1_C, edgecolor="white", label="Macro-F1"),
        Patch(facecolor="#EE6677", edgecolor="white",
              label="CNN 1D macro-F1"),
    ]
    fig.legend(handles=handles, loc="upper center",
               bbox_to_anchor=(0.5, 0.952), ncol=3, frameon=False,
               fontsize=9.2, handlelength=1.6, columnspacing=2.2,
               handletextpad=0.6)
    fig.suptitle("Regional accuracy and macro-F1 (baseline 216-feature stack)",
                 fontsize=11, y=0.985)
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.100, top=0.835,
                        hspace=0.38, wspace=0.14)
    _save(fig, "fig_regional_breakdown.png")


if __name__ == "__main__":
    fig_benchmark_accuracy_f1()
    fig_pruning_vs_variance()
    fig_mdi_global_vs_sea()
    fig_cnn_progression()
    fig_regional_breakdown()
