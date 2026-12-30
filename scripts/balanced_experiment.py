"""Train the baseline models on a class-balanced training set.

The validation and test splits are kept identical to the original global
benchmark so that balanced and original results are directly comparable.
Training classes are undersampled to the smallest training class count
(Sugarcane) using seed 42.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cropharvest_data as ch
import dataset as ds
import training as tr
from benchmark_full import (CROPHARVEST_CHANNELS, DEFAULT_CSV, META,
                            NUM_CLASSES, TARGET_CLASS, _fe_baseline,
                            run_cnn, run_trees)
from config import CLASS_NAMES, TrainingConfig
from models import CropClassifier, CropClassifier2D

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--outdir", default=str(ROOT / "outputs" / "balanced_experiment"))
    ap.add_argument("--report", default=str(ROOT / "reports" / "balanced_experiment_results.json"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    cfg = TrainingConfig(seed=args.seed, batch_size=256, epochs=40,
                         early_stop_patience=8, lr_patience=6,
                         min_class_coverage=5, baseline="lightgbm", loss="focal")
    df = pd.read_csv(args.csv)
    df = df[df[TARGET_CLASS].isin(range(NUM_CLASSES))].reset_index(drop=True)
    groups = ch.spatial_grid_groups(df)
    train_df, val_df, test_df, info = ds.train_val_test_split_grouped(df, groups=groups, config=cfg)
    print(f"[split] train {len(train_df)} / val {len(val_df)} / test {len(test_df)}")
    counts = train_df[TARGET_CLASS].value_counts().sort_index()
    print("[train counts]", counts.to_dict())
    n_min = int(counts.min())
    pieces = []
    for cls in range(NUM_CLASSES):
        sub = train_df[train_df[TARGET_CLASS] == cls]
        pieces.append(sub.sample(n=n_min, random_state=args.seed))
    train_bal = pd.concat(pieces, ignore_index=True)
    train_bal = train_bal.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    print(f"[balanced train] n={len(train_bal)} | per class {n_min}")

    train_f, channels, _ = _fe_baseline(train_bal, {}, cfg)
    val_f, _, _ = _fe_baseline(val_df, {}, cfg)
    test_f, _, _ = _fe_baseline(test_df, {}, cfg)
    temporal, static, _ = ds.discover_feature_columns(train_f, channels=list(channels), ignore_cols=META)
    feature_cols = temporal + static
    os.makedirs(args.outdir, exist_ok=True)
    results = {"meta": {"source_csv": args.csv, "seed": args.seed,
                        "split": info, "balanced_train_n": len(train_bal),
                        "balanced_per_class": n_min,
                        "class_names": CLASS_NAMES},
               "results": {}}
    def log(msg): print(f"[balanced] {msg}", flush=True)
    results["results"]["baseline"] = {}
    run_trees(train_f, test_f, cfg, feature_cols, "baseline", results["results"], log)
    device = tr.resolve_device("cpu")
    ckpt_dir = os.path.join(args.outdir, "weights")
    os.makedirs(ckpt_dir, exist_ok=True)
    run_cnn(train_f, val_f, test_f, cfg, channels, "baseline",
            results["results"], log, device,
            model_cls=CropClassifier, model_label="TemporalCNN1D",
            ckpt_dir=ckpt_dir)
    results["results"]["cnn2d"] = {}
    run_cnn(train_f, val_f, test_f, cfg, channels, "cnn2d",
            results["results"], log, device,
            model_cls=CropClassifier2D, model_label="SpectralTemporalCNN2D",
            ckpt_dir=ckpt_dir)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1, default=str)
    print(f"[saved] {args.report}")

if __name__ == "__main__":
    main()
