"""Exploratory pattern analysis for the thesis.

1. Phenology signatures: monthly mean NDVI and VH curves per class (all
   37,004 samples), plus latitude histograms and region x class composition.
2. Global test-set confusion matrix from a LightGBM retrain under the exact
   benchmark protocol (baseline 216-feature stack, seed 42, spatial-group
   split), with per-class precision/recall/F1.

Outputs:
  figures/phenology_signatures.png
  figures/confusion_matrix_global_lgbm.png
  figures/pattern_stats.json

Usage: python scripts/pattern_exploration.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cropharvest_data as ch
import dataset as ds
from baselines import run_tabular_baseline
from config import CLASS_NAMES, TrainingConfig
from benchmark_full import (CROPHARVEST_CHANNELS, DEFAULT_CSV, META,
                            NUM_CLASSES, REGIONS, TARGET_CLASS, region_of)

CLASS_COLORS = {"Rice": "#4477AA", "Corn": "#EE6677",
                "Sugarcane": "#228833", "Other": "#AA3377"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep",
          "Oct", "Nov", "Dec"]
OUTDIR = os.path.join(ROOT, "figures")


def phenology_figure(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    stats = {}
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    for ch_name, ax in (("NDVI", axes[0, 0]), ("VH", axes[0, 1])):
        for cls in range(NUM_CLASSES):
            sub = df[df[TARGET_CLASS] == cls]
            cols = [f"{ch_name}_{m}" for m in MONTHS]
            mean = sub[cols].mean().to_numpy()
            std = sub[cols].std().to_numpy()
            stats[f"{ch_name}_{CLASS_NAMES[cls]}"] = {
                "mean": [round(float(v), 4) for v in mean],
                "std": [round(float(v), 4) for v in std]}
            ax.plot(range(12), mean, color=CLASS_COLORS[CLASS_NAMES[cls]],
                    lw=1.8)
            ax.fill_between(range(12), mean - std, mean + std,
                            color=CLASS_COLORS[CLASS_NAMES[cls]], alpha=0.12)
        ax.set_xticks(range(12)); ax.set_xticklabels(MONTHS, fontsize=8)
        ax.set_title(f"Monthly {ch_name} - mean ± 1 std per class "
                     f"(n = {len(df):,})", fontsize=10)
        ax.set_ylabel(ch_name if ch_name == "NDVI" else "VH (dB)",
                      fontsize=9)
        ax.grid(alpha=0.25, lw=0.5)

    ax = axes[1, 0]
    for cls in range(NUM_CLASSES):
        lat = df.loc[df[TARGET_CLASS] == cls, "latitude"]
        ax.hist(lat, bins=np.linspace(-60, 75, 28), alpha=0.45,
                color=CLASS_COLORS[CLASS_NAMES[cls]], density=True)
    ax.set_title("Latitude distribution per class (density)", fontsize=10)
    ax.set_xlabel("latitude (°)"); ax.set_ylabel("density", fontsize=9)
    ax.grid(alpha=0.25, lw=0.5)

    ax = axes[1, 1]
    rows = []
    regions = list(REGIONS) + ["other"]
    for cls in range(NUM_CLASSES):
        sub = df[df[TARGET_CLASS] == cls]
        cnt = [int(([region_of(la, lo) for la, lo in
                     zip(sub["latitude"], sub["longitude"])]).count(r))
               for r in regions]
        rows.append(cnt)
        stats[f"region_{CLASS_NAMES[cls]}"] = dict(zip(regions, cnt))
    mat = np.array(rows, dtype=float)
    tot = mat.sum(axis=0, keepdims=True)
    mat = np.divide(mat, tot, out=np.zeros_like(mat), where=tot > 0)
    bottom = np.zeros(len(regions))
    for i, cls in enumerate(range(NUM_CLASSES)):
        ax.bar(regions, mat[i], bottom=bottom, color=CLASS_COLORS[CLASS_NAMES[cls]],
               width=0.65)
        bottom += mat[i]
    ax.set_title("Class composition per region (proportion)", fontsize=10)
    ax.set_ylabel("proportion", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(alpha=0.25, lw=0.5, axis="y")

    # One figure-level legend shared by all four panels, kept outside the
    # plotting area so it cannot cover lines, ±1 std bands, or bars.
    handles = [Line2D([0], [0], color=CLASS_COLORS[cls], lw=2.0,
                      label=cls) for cls in CLASS_NAMES]
    fig.legend(handles=handles, loc="upper center",
               bbox_to_anchor=(0.5, 0.955), ncol=4, frameon=False,
               fontsize=10, handlelength=2.0, columnspacing=2.2,
               handletextpad=0.7)

    fig.suptitle("CropHarvest full mapped dataset (n = %d) - descriptive "
                 "patterns" % len(df), fontsize=12, y=0.99)
    fig.subplots_adjust(left=0.055, right=0.990, bottom=0.070, top=0.865,
                        hspace=0.30, wspace=0.14)
    out = os.path.join(OUTDIR, "phenology_signatures.png")
    os.makedirs(OUTDIR, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved -> {os.path.relpath(out, ROOT)}")
    return stats


def confusion_figure(train_df, test_df, feature_cols, config):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import (accuracy_score, classification_report,
                                 confusion_matrix, f1_score)

    res, _ = run_tabular_baseline(train_df, test_df, config, feature_cols,
                                  "lightgbm")
    y_true = np.array(res["y_true"]); y_pred = np.array(res["y_pred"])
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    print(f"global LightGBM baseline retrain: acc {100 * acc:.2f}% | "
          f"macro-F1 {100 * f1:.2f}%")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES,
                                zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=range(NUM_CLASSES))
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    im = ax.imshow(cm, cmap="YlGnBu")
    ax.set_xticks(range(NUM_CLASSES)); ax.set_xticklabels(CLASS_NAMES,
                                                          fontsize=9)
    ax.set_yticks(range(NUM_CLASSES)); ax.set_yticklabels(CLASS_NAMES,
                                                          fontsize=9)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    fontsize=9, color="white" if cm[i, j] > cm.max() / 2
                    else "black")
    ax.set_title(f"Global test set (n = {len(y_true):,})\nLightGBM baseline "
                 f"(216 features)\nacc {100 * acc:.2f}% - macro-F1 "
                 f"{100 * f1:.2f}%", fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.85)
    out = os.path.join(OUTDIR, "confusion_matrix_global_lgbm.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved -> {os.path.relpath(out, ROOT)}")

    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES,
                                   output_dict=True, zero_division=0)
    return {"accuracy_pct": round(100 * acc, 2),
            "macro_f1_pct": round(100 * f1, 2),
            "confusion": cm.tolist(), "per_class": report}


def main():
    config = TrainingConfig(
        seed=42, batch_size=128, epochs=1, early_stop_patience=8,
        lr_patience=6, min_class_coverage=5, baseline="lightgbm", loss="focal")

    df = pd.read_csv(DEFAULT_CSV)
    df = df[df[TARGET_CLASS].isin(range(NUM_CLASSES))].reset_index(drop=True)
    print(f"rows: {len(df)}")

    stats = phenology_figure(df)

    groups = ch.spatial_grid_groups(df)
    train_df, _val_df, test_df, split_info = ds.train_val_test_split_grouped(
        df, groups=groups, config=config)
    print(f"split: {split_info.get('split_type')} | train {len(train_df)} "
          f"/ test {len(test_df)}")

    temporal, static, _ = ds.discover_feature_columns(
        train_df, channels=list(CROPHARVEST_CHANNELS), ignore_cols=META)
    feature_cols = temporal + static
    print(f"baseline features: {len(feature_cols)}")

    conf = confusion_figure(train_df, test_df, feature_cols, config)

    # region x class composition of the TEST split
    test_region_class = {}
    regions = list(REGIONS) + ["other"]
    for r in regions:
        m = [region_of(la, lo) == r for la, lo in
             zip(test_df["latitude"], test_df["longitude"])]
        sub = test_df[m]
        test_region_class[r] = {
            "n": int(len(sub)),
            "classes": {CLASS_NAMES[k]: int(v) for k, v in
                        sub[TARGET_CLASS].value_counts().sort_index().items()}}
    print(json.dumps(test_region_class, indent=2))

    os.makedirs(OUTDIR, exist_ok=True)
    with open(os.path.join(OUTDIR, "pattern_stats.json"), "w",
              encoding="utf-8") as f:
        json.dump({"phenology": stats, "lgbm_baseline": conf,
                   "test_region_class": test_region_class,
                   "split": split_info}, f, indent=2, default=str)
    print(f"saved -> {os.path.relpath(os.path.join(OUTDIR, 'pattern_stats.json'), ROOT)}")


if __name__ == "__main__":
    main()
