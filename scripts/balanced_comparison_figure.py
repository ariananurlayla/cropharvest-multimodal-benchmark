"""Compare the original global baseline with the balanced-training experiment."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "balanced_vs_original.png"

MODELS = ["LightGBM", "XGBoost", "RandomForest", "ExtraTrees",
          "TemporalCNN1D", "SpectralTemporalCNN2D"]
SHORT = ["LightGBM", "XGBoost", "Random\nForest", "Extra\nTrees",
         "CNN 1D", "CNN 2D"]
ORIG_KEYS = {"LightGBM": ("baseline", "LightGBM"),
             "XGBoost": ("baseline", "XGBoost"),
             "RandomForest": ("baseline", "RandomForest"),
             "ExtraTrees": ("baseline", "ExtraTrees"),
             "TemporalCNN1D": ("baseline", "TemporalCNN1D"),
             "SpectralTemporalCNN2D": ("cnn2d", "SpectralTemporalCNN2D")}
BAL_KEYS = {"LightGBM": ("baseline", "LightGBM"),
            "XGBoost": ("baseline", "XGBoost"),
            "RandomForest": ("baseline", "RandomForest"),
            "ExtraTrees": ("baseline", "ExtraTrees"),
            "TemporalCNN1D": ("baseline", "TemporalCNN1D"),
            "SpectralTemporalCNN2D": ("cnn2d", "SpectralTemporalCNN2D")}
CM_KEYS = {"LightGBM": "lightgbm", "XGBoost": "xgboost",
           "RandomForest": "rf", "ExtraTrees": "extratrees",
           "TemporalCNN1D": "cnn1d", "SpectralTemporalCNN2D": "cnn2d"}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    orig = json.load(open(ROOT / "reports" / "benchmark_full_results.json"))
    bal = json.load(open(ROOT / "reports" / "balanced_experiment_results.json"))
    cm = {r["model"]: r["confusion"]
          for r in json.load(open(ROOT / "figures" / "confusion_matrices_summary.json"))}
    pc = json.load(open(ROOT / "reports" / "balanced_per_class.json"))["models"]

    o_acc, o_f1, b_acc, b_f1 = [], [], [], []
    o_rec, b_rec = [], []
    for m in MODELS:
        fe, name = ORIG_KEYS[m]
        g = orig["results"][fe][name]["global"]
        o_acc.append(g["accuracy_pct"]); o_f1.append(g["macro_f1_pct"])
        fe2, name2 = BAL_KEYS[m]
        g2 = bal["results"][fe2][name2]["global"]
        b_acc.append(g2["accuracy_pct"]); b_f1.append(g2["macro_f1_pct"])
        conf = cm[CM_KEYS[m]]
        o_rec.append(100 * conf[2][2] / sum(conf[2]))
        b_rec.append(100 * pc[m]["per_class"]["Sugarcane"]["recall"])

    x = np.arange(len(MODELS))
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3),
                             gridspec_kw={"width_ratios": [1.45, 1.0],
                                          "wspace": 0.28})
    ax = axes[0]
    w = 0.19
    for j, (vals, color, label) in enumerate([
            (o_acc, "#9AA0A6", "Original: accuracy"),
            (b_acc, "#4477AA", "Balanced: accuracy"),
            (o_f1, "#CCCCCC", "Original: macro-F1"),
            (b_f1, "#EE6677", "Balanced: macro-F1")]):
        left = x + (j - 1.5) * w
        ax.bar(left, vals, w, color=color, edgecolor="white", lw=0.5,
               label=label, zorder=2)
    ax.set_xticks(x); ax.set_xticklabels(SHORT, fontsize=8.2)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Score (%)", fontsize=9)
    ax.set_title("Global test (n = 3,034): original vs balanced training",
                 fontsize=10, fontweight="bold", loc="left")
    ax.grid(axis="y", alpha=0.25, lw=0.5); ax.set_axisbelow(True)
    ax.legend(fontsize=6.6, ncol=2, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.16))

    ax = axes[1]
    ax.bar(x - 0.18, o_rec, 0.36, color="#9AA0A6", edgecolor="white",
           label="Original", zorder=2)
    ax.bar(x + 0.18, b_rec, 0.36, color="#EE6677", edgecolor="white",
           label="Balanced", zorder=2)
    for xi, v in zip(x - 0.18, o_rec):
        ax.text(xi, v + 2, f"{v:.0f}", ha="center", va="bottom", fontsize=7.2)
    for xi, v in zip(x + 0.18, b_rec):
        ax.text(xi, v + 2, f"{v:.0f}", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x); ax.set_xticklabels(SHORT, fontsize=8.2)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Recall Tebu (%)", fontsize=9)
    ax.set_title("Minority-class recall: Tebu", fontsize=10,
                 fontweight="bold", loc="left")
    ax.grid(axis="y", alpha=0.25, lw=0.5); ax.set_axisbelow(True)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")

    fig.suptitle("Balanced training (4 x 508 = 2,032 rows) vs original training "
                 "(27,636 rows); validation/test unchanged", fontsize=10.5,
                 y=0.99)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.86, bottom=0.22)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, bbox_inches="tight")
    print(f"saved -> {OUT}")


if __name__ == "__main__":
    main()
