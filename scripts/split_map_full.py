"""Spatial split-distribution map for the full-dataset benchmark.

Reproduces the exact spatial-group split of benchmark_full.py (seed 42:
~1-degree grid cells, no cell shared across splits) and draws all 37,004
samples coloured by Train/Val/Test membership, on the Natural Earth 110m
basemap, in the same 6-panel layout (global + 5 regions) as
commodity_map_full.png.

Usage:
  python scripts/split_map_full.py
    -> figures/split_map_full.png (300 DPI)
"""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cropharvest_data as ch
import dataset as ds
from config import TrainingConfig
from benchmark_full import (DEFAULT_CSV, TARGET_CLASS, NUM_CLASSES, REGIONS,
                            REGION_BBOX, region_of, _naturalearth_path)

# Colourblind-safe trio (Paul Tol bright, validated for the project's other
# figures): draw order Train -> Val -> Test so the smallest split sits on top.
SPLIT_COLORS = {"Train": "#4477AA", "Val": "#EE6677", "Test": "#228833"}
SPLIT_ORDER = ["Train", "Val", "Test"]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, PathPatch

    # -- exact benchmark protocol: same config, same split (deterministic) --
    config = TrainingConfig(
        seed=42, batch_size=128, epochs=1, early_stop_patience=8,
        lr_patience=6, min_class_coverage=5, baseline="lightgbm", loss="focal")

    df = pd.read_csv(DEFAULT_CSV)
    df = df[df[TARGET_CLASS].isin(range(NUM_CLASSES))].reset_index(drop=True)
    df["_uid"] = range(len(df))   # survives the split's index reset

    groups = ch.spatial_grid_groups(df)
    train_df, val_df, test_df, split_info = ds.train_val_test_split_grouped(
        df, groups=groups, config=config)
    print(f"split: {split_info.get('split_type')} | train {len(train_df)} "
          f"({split_info.get('train_groups')} groups) / val {len(val_df)} "
          f"({split_info.get('val_groups')}) / test {len(test_df)} "
          f"({split_info.get('test_groups')})")

    split_of = {}
    for label, sub in (("Train", train_df), ("Val", val_df),
                       ("Test", test_df)):
        for uid in sub["_uid"]:
            split_of[uid] = label
    df["split"] = [split_of[i] for i in df["_uid"]]

    # -- figure: same panels + basemap as make_commodity_map() --
    country_path = _naturalearth_path()
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.8))
    panels = [("global", None)] + [(r, REGION_BBOX[r]) for r in REGIONS]
    for ax, (name, bbox) in zip(axes.flat, panels):
        if country_path is not None:
            ax.add_patch(PathPatch(country_path, facecolor="#f2f3f2",
                                   edgecolor="#9aa0a6", linewidth=0.3,
                                   zorder=0.9))
        sub = df if name == "global" else df[
            [region_of(la, lo) == name
             for la, lo in zip(df["latitude"], df["longitude"])]]
        counts = {}
        for label in SPLIT_ORDER:
            m = (sub["split"] == label).to_numpy()
            counts[label] = int(m.sum())
            ax.scatter(sub["longitude"][m], sub["latitude"][m], s=4,
                       c=SPLIT_COLORS[label], alpha=0.65, lw=0, zorder=3)
        if bbox:
            ax.set_xlim(bbox[0], bbox[1])
            ax.set_ylim(bbox[2], bbox[3])
        ax.set_title(f"{name.capitalize()}  (train {counts['Train']:,} / "
                     f"val {counts['Val']:,} / test {counts['Test']:,})",
                     fontsize=11)
        ax.grid(alpha=0.25, lw=0.5)
        ax.set_xticks([])
        ax.set_yticks([])

    handles = [Patch(color=SPLIT_COLORS[label],
                     label=f"{label} (n = {n:,} - {g} groups)")
               for label, (n, g) in
               zip(SPLIT_ORDER,
                   [(len(train_df), split_info.get("train_groups")),
                    (len(val_df), split_info.get("val_groups")),
                    (len(test_df), split_info.get("test_groups"))])]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               title="Spatial-group split (seed 42) - ~1-degree grid cells",
               fontsize=10)
    fig.suptitle("CropHarvest spatial split distribution - full mapped "
                 "dataset (n = %d, no cell shared across splits)" % len(df),
                 fontsize=13, y=0.98)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))

    outpath = os.path.join(ROOT, "figures", "split_map_full.png")
    fig.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved -> {os.path.relpath(outpath, ROOT)}")


if __name__ == "__main__":
    main()
