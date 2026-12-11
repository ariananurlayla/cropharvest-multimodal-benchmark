"""Global test-set confusion matrices for all six models.

The benchmark results JSON stores aggregate metrics only, so this script
reconstructs the exact spatial-group test split and regenerates predictions:

* tree models are retrained with the released baselines on the baseline
  216-feature stack (seed 42);
* CNN 1D and CNN 2D predictions are read from the checkpoints of a completed
  benchmark run (``weights/ckpt_baseline.pt`` and ``weights/ckpt_cnn2d.pt``).

Outputs (``figures/`` by default):
  confusion_matrix_global_lgbm.png
  confusion_matrix_global_xgboost.png
  confusion_matrix_global_randomforest.png
  confusion_matrix_global_extratrees.png
  confusion_matrix_global_cnn1d.png
  confusion_matrix_global_cnn2d.png
  confusion_matrices_all_models.png
  confusion_matrices_summary.json

Example:
  python scripts/confusion_matrices.py \
      --csv data/cropharvest/cropharvest_features_o50000_s42.csv \
      --run-dir outputs/benchmark_full_20261118_074127
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cropharvest_data as ch
import dataset as ds
import training as tr
from baselines import run_tabular_baseline
from benchmark_full import (CROPHARVEST_CHANNELS, DEFAULT_CSV, META,
                            NUM_CLASSES, TARGET_CLASS, _fe_baseline,
                            metrics_on)
from config import CLASS_NAMES, TrainingConfig
from models import CropClassifier, CropClassifier2D

TREE_MODELS = (
    ("lightgbm", "LightGBM", "confusion_matrix_global_lgbm.png"),
    ("xgboost", "XGBoost", "confusion_matrix_global_xgboost.png"),
    ("rf", "Random Forest", "confusion_matrix_global_randomforest.png"),
    ("extratrees", "Extra Trees", "confusion_matrix_global_extratrees.png"),
)

CNN_MODELS = (
    ("cnn1d", "Temporal CNN 1D", "ckpt_baseline.pt", CropClassifier,
     "confusion_matrix_global_cnn1d.png"),
    ("cnn2d", "Spectral-Temporal CNN 2D", "ckpt_cnn2d.pt", CropClassifier2D,
     "confusion_matrix_global_cnn2d.png"),
)


def split_data(csv_path: str, config: TrainingConfig):
    df = pd.read_csv(csv_path)
    df = df[df[TARGET_CLASS].isin(range(NUM_CLASSES))].reset_index(drop=True)
    groups = ch.spatial_grid_groups(df)
    train_df, val_df, test_df, info = ds.train_val_test_split_grouped(
        df, groups=groups, config=config)
    print(f"[split] train {len(train_df)} / val {len(val_df)} / "
          f"test {len(test_df)} | {info}")
    return train_df, val_df, test_df


def baseline_features(train_df, val_df, test_df, config):
    train_f, channels, meta = _fe_baseline(train_df, {}, config)
    val_f, _, _ = _fe_baseline(val_df, {}, config)
    test_f, _, _ = _fe_baseline(test_df, {}, config)
    temporal, static, _ = ds.discover_feature_columns(
        train_f, channels=list(channels), ignore_cols=META)
    feature_cols = temporal + static
    print(f"[features] {len(channels)} channels | {len(feature_cols)} features "
          f"({len(temporal)} temporal + {len(static)} static)")
    return train_f, val_f, test_f, list(channels), feature_cols


def cnn_predictions(train_f, val_f, test_f, channels, config, run_dir,
                    ckpt_name, model_cls, device):
    import torch

    train_dl, val_dl, test_dl, train_ds = ds.build_dataloaders(
        train_f, val_f, test_f, config, "classification",
        channels=channels, ignore_cols=META)
    model = model_cls(config, len(train_ds.channels), train_ds.n_static,
                      NUM_CLASSES).to(device)
    ckpt_path = Path(run_dir) / "weights" / ckpt_name
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    preds = tr.predict(model, test_dl.dataset, device)
    y_true = np.asarray(test_dl.dataset.y)
    print(f"[cnn] {ckpt_name}: epoch {ckpt.get('epoch')} | "
          f"val_loss {ckpt.get('val_loss'):.4f}")
    return y_true, preds


def matrix(y_true, y_pred):
    from sklearn.metrics import confusion_matrix
    return confusion_matrix(y_true, y_pred, labels=range(NUM_CLASSES))


def draw_single(cm, label, acc, f1, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter

    fig, ax = plt.subplots(figsize=(5.6, 4.9))
    im = ax.imshow(cm, cmap="YlGnBu")
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_xticklabels(CLASS_NAMES, fontsize=11)
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_yticklabels(CLASS_NAMES, fontsize=11)
    ax.set_xlabel("predicted", fontsize=11)
    ax.set_ylabel("true", fontsize=11)
    cutoff = cm.max() / 2
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    fontsize=11, color="white" if cm[i, j] > cutoff else "black")
    ax.set_title(f"Global test set (n = {int(cm.sum()):,})\n{label} "
                 f"(216 features)\nacc {acc:.2f}% - macro-F1 {f1:.2f}%",
                 fontsize=12)
    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    cbar.ax.tick_params(labelsize=10)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out_path}")


def draw_composite(records, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import StrMethodFormatter

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    vmax = max(int(r["confusion"][i][j])
               for r in records for i in range(NUM_CLASSES)
               for j in range(NUM_CLASSES))
    norm = LogNorm(vmin=1, vmax=vmax)
    im = None
    for ax, rec, letter in zip(axes.ravel(), records, "abcdef"):
        cm = np.asarray(rec["confusion"])
        im = ax.imshow(cm, cmap="YlGnBu", norm=norm)
        ax.set_xticks(range(NUM_CLASSES))
        ax.set_xticklabels(CLASS_NAMES, fontsize=9, rotation=25, ha="right")
        ax.set_yticks(range(NUM_CLASSES))
        ax.set_yticklabels(CLASS_NAMES, fontsize=9)
        ax.set_xlabel("predicted", fontsize=9)
        ax.set_ylabel("true", fontsize=9)
        ax.set_title(f"({letter}) {rec['label']}\n"
                     f"acc {rec['accuracy_pct']:.2f}% | "
                     f"macro-F1 {rec['macro_f1_pct']:.2f}%", fontsize=10)
        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                val = cm[i, j]
                ax.text(j, i, f"{val:,}", ha="center", va="center",
                        fontsize=8.5,
                        color="white" if norm(val) > 0.55 else "black")
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.55, pad=0.02)
    cbar.set_label("count (log scale)")
    cbar.ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    fig.suptitle("Global test set (n = 3,034): confusion matrices of all six "
                 "models on the baseline 216-feature stack", fontsize=13)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--run-dir", required=True,
                    help="completed benchmark_full_<ts> directory with weights/")
    ap.add_argument("--outdir", default=str(ROOT / "figures"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--skip-trees", action="store_true")
    ap.add_argument("--skip-cnn", action="store_true")
    args = ap.parse_args()

    config = TrainingConfig(
        seed=42, batch_size=256, epochs=40, early_stop_patience=8,
        lr_patience=6, min_class_coverage=5, baseline="lightgbm", loss="focal")
    os.makedirs(args.outdir, exist_ok=True)

    train_df, val_df, test_df = split_data(args.csv, config)
    train_f, val_f, test_f, channels, feature_cols = baseline_features(
        train_df, val_df, test_df, config)
    device = tr.resolve_device(args.device)

    records = []
    if not args.skip_trees:
        for model_name, label, filename in TREE_MODELS:
            res, _ = run_tabular_baseline(
                train_f, test_f, config, feature_cols, model_name)
            y_true = np.asarray(res["y_true"])
            y_pred = np.asarray(res["y_pred"])
            cm = matrix(y_true, y_pred)
            met = metrics_on(y_true, y_pred)
            rec = {"model": model_name, "label": label,
                   "accuracy_pct": met["accuracy_pct"],
                   "macro_f1_pct": met["macro_f1_pct"],
                   "n": met["n"], "confusion": cm.tolist()}
            records.append(rec)
            draw_single(cm, label, met["accuracy_pct"], met["macro_f1_pct"],
                        os.path.join(args.outdir, filename))

    if not args.skip_cnn:
        for key, label, ckpt_name, model_cls, filename in CNN_MODELS:
            y_true, y_pred = cnn_predictions(
                train_f, val_f, test_f, channels, config, args.run_dir,
                ckpt_name, model_cls, device)
            cm = matrix(y_true, y_pred)
            met = metrics_on(y_true, y_pred)
            rec = {"model": key, "label": label,
                   "accuracy_pct": met["accuracy_pct"],
                   "macro_f1_pct": met["macro_f1_pct"],
                   "n": met["n"], "confusion": cm.tolist()}
            records.append(rec)
            draw_single(cm, label, met["accuracy_pct"], met["macro_f1_pct"],
                        os.path.join(args.outdir, filename))

    # keep a fixed panel order even when one branch is skipped
    order = {name: i for i, (name, *_rest) in enumerate(
        list(TREE_MODELS) + list(CNN_MODELS))}
    records.sort(key=lambda r: order.get(r["model"], 99))
    draw_composite(records, os.path.join(args.outdir,
                                         "confusion_matrices_all_models.png"))
    with open(os.path.join(args.outdir, "confusion_matrices_summary.json"),
              "w", encoding="utf-8") as f:
        json.dump(records, f, indent=1)
    print(f"[saved] {os.path.join(args.outdir, 'confusion_matrices_summary.json')}")


if __name__ == "__main__":
    main()
