"""Per-class metrics for the balanced-training experiment.

Rebuilds the same balanced training split and baseline features as
``scripts/balanced_experiment.py``, retrains the four tree models, and loads
the saved CNN checkpoints to report recall/F1 per class and confusion matrices.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import baselines as bl
import cropharvest_data as ch
import dataset as ds
import training as tr
from benchmark_full import (CROPHARVEST_CHANNELS, META, NUM_CLASSES,
                            TARGET_CLASS, _fe_baseline, DEFAULT_CSV)
from config import CLASS_NAMES, TrainingConfig
from models import CropClassifier, CropClassifier2D


def main():
    csv = os.environ.get("BALANCED_CSV", str(DEFAULT_CSV))
    cfg = TrainingConfig(seed=42, batch_size=256, epochs=40,
                         early_stop_patience=8, lr_patience=6,
                         min_class_coverage=5, baseline="lightgbm", loss="focal")
    df = pd.read_csv(csv)
    df = df[df[TARGET_CLASS].isin(range(NUM_CLASSES))].reset_index(drop=True)
    groups = ch.spatial_grid_groups(df)
    train_df, val_df, test_df, _ = ds.train_val_test_split_grouped(df, groups=groups, config=cfg)
    n_min = int(train_df[TARGET_CLASS].value_counts().min())
    pieces = []
    for cls in range(NUM_CLASSES):
        sub = train_df[train_df[TARGET_CLASS] == cls]
        pieces.append(sub.sample(n=n_min, random_state=42))
    train_bal = pd.concat(pieces, ignore_index=True)
    train_bal = train_bal.sample(frac=1.0, random_state=42).reset_index(drop=True)
    train_f, channels, _ = _fe_baseline(train_bal, {}, cfg)
    val_f, _, _ = _fe_baseline(val_df, {}, cfg)
    test_f, _, _ = _fe_baseline(test_df, {}, cfg)
    temporal, static, _ = ds.discover_feature_columns(
        train_f, channels=list(channels), ignore_cols=META)
    feature_cols = temporal + static
    y_true = test_f[TARGET_CLASS].to_numpy()

    out = {
        "n_test": int(len(test_f)),
        "balanced_train_n": int(len(train_bal)),
        "models": {},
    }

    def record(name, y_pred, extra=None):
        cm = confusion_matrix(y_true, y_pred, labels=range(NUM_CLASSES)).tolist()
        rep = classification_report(y_true, y_pred, labels=range(NUM_CLASSES),
                                    target_names=CLASS_NAMES, output_dict=True,
                                    zero_division=0)
        out["models"][name] = {
            "accuracy_pct": round(float((y_true == y_pred).mean() * 100), 2),
            "macro_f1_pct": round(float(rep["macro avg"]["f1-score"] * 100), 2),
            "per_class": {k: {"precision": round(rep[k]["precision"], 3),
                              "recall": round(rep[k]["recall"], 3),
                              "f1": round(rep[k]["f1-score"], 3),
                              "support": int(rep[k]["support"])}
                          for k in CLASS_NAMES},
            "confusion_matrix": cm,
        }
        if extra:
            out["models"][name].update(extra)

    for model_name in ("lightgbm", "xgboost", "rf", "extratrees"):
        res, _ = bl.run_tabular_baseline(train_f, test_f, cfg, feature_cols, model_name)
        record(res["model"], np.asarray(res["y_pred"]))

    device = tr.resolve_device("cpu")
    ignore = META
    tr.set_seed(42)
    train_dl, val_dl, test_dl, train_ds = ds.build_dataloaders(
        train_f, val_f, test_f, cfg, "classification",
        channels=list(channels), ignore_cols=ignore)
    for model_name, ckpt_path, cls in [
            ("TemporalCNN1D", ROOT / "outputs" / "balanced_experiment" / "weights" / "ckpt_baseline.pt",
             CropClassifier),
            ("SpectralTemporalCNN2D", ROOT / "outputs" / "balanced_experiment" / "weights" / "ckpt_cnn2d.pt",
             CropClassifier2D)]:
        ck = torch.load(ckpt_path, map_location="cpu")
        model = cls(cfg, len(train_ds.channels), train_ds.n_static, NUM_CLASSES)
        model.load_state_dict(ck["state_dict"])
        model.to(device)
        y_pred = tr.predict(model, test_dl.dataset, device)
        record(model_name, y_pred,
               {"checkpoint_epoch": int(ck["epoch"]),
                "checkpoint_val_loss": round(float(ck["val_loss"]), 4)})

    with open(ROOT / "reports" / "balanced_per_class.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
