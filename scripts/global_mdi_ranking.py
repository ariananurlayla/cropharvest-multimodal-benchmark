"""Global (full-dataset) Random-Forest MDI ranking of the 18 CropHarvest
channels, computed with the exact split and protocol of benchmark_full.py
(seed 42, spatial-group split, TRAIN split only - no leakage).

Persists the ranking as <results_dir>/feature_selection.json next to the
benchmark results.json and prints the ranking table.

Usage:
  python scripts/global_mdi_ranking.py [results_dir]
    results_dir - a benchmark_full run directory (default: latest
                  outputs/benchmark_full_* containing a results.json)
"""
import glob
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import feature_engineering as fe
import cropharvest_data as ch
import dataset as ds
from config import TrainingConfig
from benchmark_full import (CROPHARVEST_CHANNELS, TARGET_CLASS, NUM_CLASSES,
                            DEFAULT_CSV, _discover)


def main():
    if len(sys.argv) > 1:
        outdir = sys.argv[1]
    else:
        candidates = sorted(glob.glob(
            os.path.join(ROOT, "outputs", "benchmark_full_*")))
        candidates = [d for d in candidates
                      if os.path.exists(os.path.join(d, "results.json"))]
        if not candidates:
            raise SystemExit("no benchmark_full run dir with results.json found")
        outdir = candidates[-1]

    config = TrainingConfig(
        seed=42, batch_size=128, epochs=1, early_stop_patience=8,
        lr_patience=6, min_class_coverage=5, baseline="lightgbm", loss="focal")

    df = pd.read_csv(DEFAULT_CSV)
    df = df[df[TARGET_CLASS].isin(range(NUM_CLASSES))].reset_index(drop=True)

    groups = ch.spatial_grid_groups(df)
    train_df, _val_df, _test_df, split_info = ds.train_val_test_split_grouped(
        df, groups=groups, config=config)
    print(f"split: {split_info.get('split_type')} | train {len(train_df)} "
          f"rows | groups {split_info.get('train_groups')}")

    temporal, static, _ = _discover(train_df, CROPHARVEST_CHANNELS)
    y = train_df[TARGET_CLASS].to_numpy()
    kept, report = fe.select_channels(
        train_df, y, temporal, static, list(CROPHARVEST_CHANNELS),
        "importance:18", config.seed)

    out = {"protocol": "Random Forest MDI (400 trees), train split only, "
                       "seed 42, spatial-group split identical to "
                       "benchmark_full.py",
           "split": split_info, "train_n": int(len(train_df)),
           "selection_report": report}
    out_json = os.path.join(outdir, "feature_selection.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"saved -> {os.path.relpath(out_json, ROOT)}\n")

    print(f"{'rank':>4}  {'channel':22} {'MDI':>9}  {'share %':>7}")
    total = sum(report["scores"].values())
    for i, (c, s) in enumerate(sorted(report["scores"].items(),
                                      key=lambda kv: -kv[1]), 1):
        print(f"{i:>4}  {c:22} {s:9.5f}  {100 * s / total:6.2f}")


if __name__ == "__main__":
    main()
