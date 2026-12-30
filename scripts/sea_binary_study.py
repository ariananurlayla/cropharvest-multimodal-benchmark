"""Binary Padi-vs-Tebu study for the Southeast Asia (SEA) subset.

The original SEA subset contains four classes, but Corn and Other each have a
single sample.  Evaluating a four-class model on that subset is not meaningful,
so this script keeps only the two classes with enough samples (Rice/Padi and
Sugarcane/Tebu) and reruns the baseline and MDI-top-9 experiments.

Inputs
------
--features : full CropHarvest feature CSV (same file used by benchmark_full.py)
--split    : stripped SEA split assignment (reports/sea_split_assignment.csv)
             containing source_dataset, cropharvest_index, crop_class, split

Outputs
-------
reports/sea_binary_results.json     metrics, selections, predictions
reports/sea_binary_selection.json   MDI/SHAP channel-selection report
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import baselines as bl
import cropharvest_data as ch
import dataset as ds
import feature_engineering as fe
import training as tr
from benchmark_full import (CROPHARVEST_CHANNELS, META, TARGET_CLASS,
                            _ignore_unkept)
from config import TrainingConfig
from models import CropClassifier

CLASS_NAMES_BIN = ["Padi", "Tebu"]
SEED = 42
IGNORE = META + ["split"]


def merge_sea(features_csv: str, split_csv: str) -> pd.DataFrame:
    df = pd.read_csv(features_csv)
    split = pd.read_csv(split_csv)
    keys = ["source_dataset", "cropharvest_index"]
    keep = keys + ["latitude", "longitude", "split"]
    sea = split[keep].merge(
        df.drop(columns=[c for c in ["latitude", "longitude", "split"] if c in df]),
        on=keys, how="left", validate="one_to_one")
    if sea[TARGET_CLASS].isna().any():
        raise RuntimeError("some SEA split rows are missing from the feature CSV")
    # Keep Rice (0) and Sugarcane (2); remap Sugarcane to class 1.
    sea = sea[sea[TARGET_CLASS].isin([0, 2])].copy()
    sea[TARGET_CLASS] = sea[TARGET_CLASS].map({0: 0, 2: 1})
    return sea.reset_index(drop=True)


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    report = {}
    for i, name in enumerate(CLASS_NAMES_BIN):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        report[name] = {"precision": round(float(prec), 3),
                        "recall": round(float(rec), 3),
                        "f1": round(float(f1), 3),
                        "support": int(cm[i, :].sum())}
    return {
        "n": int(len(y_true)),
        "accuracy_pct": round(float(accuracy_score(y_true, y_pred)) * 100, 2),
        "macro_f1_pct": round(float(f1_score(y_true, y_pred, average="macro",
                                             labels=[0, 1], zero_division=0)) * 100, 2),
        "confusion_matrix": cm.tolist(),
        "per_class": report,
    }


def keep_channels(df: pd.DataFrame, channels) -> pd.DataFrame:
    drop = [c for c in df.columns if c not in META
            and c != TARGET_CLASS and c in _ignore_unkept(CROPHARVEST_CHANNELS, channels)]
    return df.drop(columns=drop)


def feature_columns(train_df, channels):
    temporal, static, _ = ds.discover_feature_columns(
        train_df, channels=list(channels), ignore_cols=IGNORE)
    return temporal + static


def run_cnn_binary(train_df, val_df, test_df, cfg, channels, tag,
                   out_dir, device):
    ignore = IGNORE + _ignore_unkept(CROPHARVEST_CHANNELS, channels)
    train_dl, val_dl, test_dl, train_ds = ds.build_dataloaders(
        train_df, val_df, test_df, cfg, "classification",
        channels=list(channels), ignore_cols=ignore)
    tr.set_seed(cfg.seed)
    model = CropClassifier(cfg, len(train_ds.channels), train_ds.n_static,
                           2).to(device)
    criterion, _ = tr.build_loss_fn(cfg, "classification", train_ds.y, num_classes=2)
    ckpt = os.path.join(out_dir, f"sea_binary_{tag}_cnn1d.pt")
    t0 = time.time()
    tr.train_model(model, train_dl, val_dl, criterion, "classification",
                   cfg, device, ckpt)
    met = tr.evaluate_final(model, test_dl, "classification", device,
                            class_names=CLASS_NAMES_BIN)
    preds = tr.predict(model, test_dl.dataset, device)
    y_true = test_dl.dataset.y
    met.update({"seconds": round(time.time() - t0, 1)})
    return met, np.asarray(y_true), np.asarray(preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=str(
        ROOT / "data" / "cropharvest" / "cropharvest_features_o50000_s42.csv"))
    ap.add_argument("--split", default=str(ROOT / "reports" / "sea_split_assignment.csv"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "sea_binary_results.json"))
    ap.add_argument("--selection-out", default=str(ROOT / "reports" / "sea_binary_selection.json"))
    ap.add_argument("--weights-dir", default=str(ROOT / "outputs" / "sea_binary"))
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    os.makedirs(args.weights_dir, exist_ok=True)
    sea = merge_sea(args.features, args.split)
    print(f"[SEA binary] n={len(sea)} | "
          f"classes={sea[TARGET_CLASS].value_counts().sort_index().to_dict()} | "
          f"split={sea['split'].value_counts().to_dict()}")

    train_df = sea[sea["split"] == "train"].reset_index(drop=True)
    val_df = sea[sea["split"] == "val"].reset_index(drop=True)
    test_df = sea[sea["split"] == "test"].reset_index(drop=True)
    print("[SEA binary] train/val/test:",
          {k: int(v) for k, v in train_df[TARGET_CLASS].value_counts().sort_index().items()},
          {k: int(v) for k, v in val_df[TARGET_CLASS].value_counts().sort_index().items()},
          {k: int(v) for k, v in test_df[TARGET_CLASS].value_counts().sort_index().items()})

    cfg = TrainingConfig(seed=SEED, batch_size=64, epochs=150,
                         early_stop_patience=20, lr_patience=10,
                         min_class_coverage=5, baseline="lightgbm",
                         loss="focal")

    # --- MDI channel selection on the binary training split (train only) ---
    temporal, static, channels = ds.discover_feature_columns(
        train_df, channels=list(CROPHARVEST_CHANNELS), ignore_cols=IGNORE)
    y_train = train_df[TARGET_CLASS].to_numpy()
    kept, selection_report = fe.select_channels(
        train_df, y_train, temporal, static, list(CROPHARVEST_CHANNELS),
        "importance:9", SEED)

    # SHAP cross-check on the same 18-channel stack (train only)
    x = fe._train_matrix(train_df, temporal, static)
    imp_model = fe.fit_importance_model(x, y_train, SEED)
    mdi_scores = fe.channel_importance_scores(imp_model, temporal,
                                              list(CROPHARVEST_CHANNELS))
    shap = fe.shap_scores(imp_model, x, temporal, list(CROPHARVEST_CHANNELS), SEED)
    rho = float(spearmanr([mdi_scores[c] for c in CROPHARVEST_CHANNELS],
                          [shap[c] for c in CROPHARVEST_CHANNELS]).statistic)
    top7_mdi = sorted(CROPHARVEST_CHANNELS, key=mdi_scores.get, reverse=True)[:7]
    top7_shap = sorted(CROPHARVEST_CHANNELS, key=shap.get, reverse=True)[:7]
    selection_report.update({
        "mdi_scores": {c: round(float(v), 6) for c, v in mdi_scores.items()},
        "shap_scores": {c: round(float(v), 6) for c, v in shap.items()},
        "shap_spearman_rho": round(rho, 6),
        "top7_mdi": top7_mdi,
        "top7_shap": top7_shap,
        "top7_identical": top7_mdi == top7_shap,
    })
    print(f"[SEA binary] MDI top-9: {kept}")
    print(f"[SEA binary] SHAP rho={rho:.4f}; top7 identical={top7_mdi == top7_shap}")
    with open(args.selection_out, "w", encoding="utf-8") as f:
        json.dump(selection_report, f, indent=1)

    device = tr.resolve_device(args.device)
    configs = {
        "baseline": list(CROPHARVEST_CHANNELS),
        "mdi9": list(kept),
    }
    results = {
        "description": "Binary Padi-vs-Tebu SEA study. Corn and Other singletons "
                       "were excluded before training/evaluation.",
        "n_source_rows": 126,
        "n_excluded_singletons": 2,
        "n_kept": int(len(sea)),
        "class_names": CLASS_NAMES_BIN,
        "split_counts": {
            "train": {k: int(v) for k, v in train_df[TARGET_CLASS].value_counts().sort_index().items()},
            "val": {k: int(v) for k, v in val_df[TARGET_CLASS].value_counts().sort_index().items()},
            "test": {k: int(v) for k, v in test_df[TARGET_CLASS].value_counts().sort_index().items()},
        },
        "selection": selection_report,
        "results": {},
        "test_rows": [
            {"latitude": float(r.latitude), "longitude": float(r.longitude),
             "crop_class": int(r.crop_class), "source_dataset": r.source_dataset,
             "cropharvest_index": int(r.cropharvest_index)}
            for r in test_df.itertuples()
        ],
    }

    y_test = test_df[TARGET_CLASS].to_numpy()
    for name, chans in configs.items():
        results["results"][name] = {}
        tr_f = keep_channels(train_df, chans)
        va_f = keep_channels(val_df, chans)
        te_f = keep_channels(test_df, chans)
        fcols = feature_columns(tr_f, chans)
        print(f"\n[SEA binary] === {name}: {len(chans)} channels, {len(fcols)} features ===")
        for model_name in ("lightgbm", "xgboost", "rf", "extratrees"):
            t0 = time.time()
            res, _ = bl.run_tabular_baseline(tr_f, te_f, cfg, fcols, model_name)
            pred = np.asarray(res["y_pred"])
            m = metrics(y_test, pred)
            m["seconds"] = round(time.time() - t0, 1)
            results["results"][name][res["model"]] = m
            results["results"][name][res["model"]]["y_true"] = y_test.tolist()
            results["results"][name][res["model"]]["y_pred"] = pred.tolist()
            print(f"[SEA binary] {name}/{res['model']}: "
                  f"acc={m['accuracy_pct']} F1={m['macro_f1_pct']}")

        met, yt, yp = run_cnn_binary(tr_f, va_f, te_f, cfg, chans, name,
                                     args.weights_dir, device)
        results["results"][name]["TemporalCNN1D"] = {
            **met, "y_true": yt.tolist(), "y_pred": yp.tolist()}
        print(f"[SEA binary] {name}/TemporalCNN1D: "
              f"acc={met['test_accuracy_pct']} F1={met['macro_f1_pct']}")

    # error records for the test rows (all models)
    errs = {}
    for name, models in results["results"].items():
        for mname, m in models.items():
            errs[f"{name}/{mname}"] = [
                {"latitude": results["test_rows"][i]["latitude"],
                 "longitude": results["test_rows"][i]["longitude"],
                 "true": CLASS_NAMES_BIN[int(yt_i)],
                 "pred": CLASS_NAMES_BIN[int(yp_i)]}
                for i, (yt_i, yp_i) in enumerate(zip(m["y_true"], m["y_pred"]))
                if int(yt_i) != int(yp_i)
            ]
    results["errors"] = errs
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    print(f"\n[saved] {args.out}")
    for k, v in errs.items():
        print(f"[errors] {k}: {len(v)}")


if __name__ == "__main__":
    main()
