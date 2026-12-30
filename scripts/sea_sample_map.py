"""Map the 126 SEA points and analyse spatial separation of the split.

Inputs
------
reports/sea_split_assignment.csv  (stripped metadata for the 126 SEA rows)

Outputs
-------
figures/sea_sample_map.png
reports/sea_leakage_analysis.json

The split is grouped by ~1-degree lat/lon cells.  The script reports:
  * counts of points per cell and per split;
  * which test cells touch train/val cells (Chebyshev cell distance 1);
  * the minimum haversine distance from a test point to a train/val point,
    including the nearest across-cell pair.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark_full import _naturalearth_path
from config import TrainingConfig  # noqa: F401  (kept for split provenance)

SPLIT_CSV = ROOT / "reports" / "sea_split_assignment.csv"
OUT_FIG = ROOT / "figures" / "sea_sample_map.png"
OUT_JSON = ROOT / "reports" / "sea_leakage_analysis.json"

CLASS_COLORS = {0: "#4477AA", 1: "#EE6677", 2: "#228833", 3: "#AA3377"}
CLASS_LABELS = {0: "Padi", 1: "Jagung", 2: "Tebu", 3: "Lainnya"}
SPLIT_MARKERS = {"train": "o", "val": "s", "test": "^"}
SPLIT_ORDER = ["train", "val", "test"]


def haversine(lat1, lon1, lat2, lon2):
    r = 6371.0088
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dlam = np.radians(lon2 - lon1)
    a = (np.sin(dphi / 2) ** 2
         + np.cos(p1) * np.cos(p2) * np.sin(dlam / 2) ** 2)
    return 2 * r * np.arcsin(np.sqrt(a))


def cell_id(lat, lon):
    return (int(round(lat)), int(round(lon)))


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, PathPatch, Rectangle
    from matplotlib.lines import Line2D

    df = pd.read_csv(SPLIT_CSV)
    df["cell_lat"] = (df["latitude"]).round().astype(int)
    df["cell_lon"] = (df["longitude"]).round().astype(int)
    df["cell"] = [f"{a}_{b}" for a, b in zip(df["cell_lat"], df["cell_lon"])]

    # ---- quantitative separation -----------------------------------------
    cells = df.groupby(["cell", "cell_lat", "cell_lon", "split"]).size().reset_index(name="n")
    cell_split = {(int(r.cell_lat), int(r.cell_lon)): r.split
                  for r in cells.itertuples()}
    test_cells = sorted({(int(r.cell_lat), int(r.cell_lon))
                         for r in df[df["split"] == "test"].itertuples()})
    train_cells = sorted({(int(r.cell_lat), int(r.cell_lon))
                          for r in df[df["split"] == "train"].itertuples()})
    val_cells = sorted({(int(r.cell_lat), int(r.cell_lon))
                        for r in df[df["split"] == "val"].itertuples()})

    def touching(cell, others):
        return sorted([o for o in others
                       if max(abs(cell[0] - o[0]), abs(cell[1] - o[1])) <= 1
                       and o != cell])

    adjacent = {
        "test_to_train": {f"{a}_{b}": [f"{x}_{y}" for x, y in touching((a, b), train_cells)]
                          for a, b in test_cells},
        "test_to_val": {f"{a}_{b}": [f"{x}_{y}" for x, y in touching((a, b), val_cells)]
                        for a, b in test_cells},
        "test_to_train_min_cell_chebyshev": {},
    }
    for c, nbrs in adjacent["test_to_train"].items():
        a, b = map(int, c.split("_"))
        if train_cells:
            adjacent["test_to_train_min_cell_chebyshev"][c] = int(min(
                max(abs(a - x), abs(b - y)) for x, y in train_cells))

    te = df[df["split"] == "test"].reset_index(drop=True)
    tr = df[df["split"] == "train"].reset_index(drop=True)
    va = df[df["split"] == "val"].reset_index(drop=True)

    def nearest_pairs(src, dst):
        rows = []
        for i, s in src.iterrows():
            d = haversine(s["latitude"], s["longitude"],
                          dst["latitude"].to_numpy(), dst["longitude"].to_numpy())
            j = int(np.argmin(d))
            rows.append({
                "test_row": i,
                "test_lat": float(s["latitude"]), "test_lon": float(s["longitude"]),
                "test_class": CLASS_LABELS[int(s["crop_class"])],
                "nearest_lat": float(dst.loc[j, "latitude"]),
                "nearest_lon": float(dst.loc[j, "longitude"]),
                "nearest_class": CLASS_LABELS[int(dst.loc[j, "crop_class"])],
                "nearest_split": str(dst.loc[j, "split"]),
                "distance_km": round(float(d[j]), 3),
                "cross_cell": bool(s["cell"] != dst.loc[j, "cell"]),
            })
        return rows

    nearest_train = nearest_pairs(te, tr)
    nearest_val = nearest_pairs(te, va)
    min_train = min(nearest_train, key=lambda r: r["distance_km"])
    min_val = min(nearest_val, key=lambda r: r["distance_km"]) if nearest_val else None

    def summary(rows):
        ds = [r["distance_km"] for r in rows]
        return {
            "min_km": round(float(min(ds)), 3),
            "median_km": round(float(np.median(ds)), 3),
            "max_km": round(float(max(ds)), 3),
            "n_within_5km": int(sum(d <= 5 for d in ds)),
            "n_within_10km": int(sum(d <= 10 for d in ds)),
            "n_within_25km": int(sum(d <= 25 for d in ds)),
            "n_cross_cell_nearest": int(sum(r["cross_cell"] for r in rows)),
        }

    report = {
        "n_rows": int(len(df)),
        "class_counts": {CLASS_LABELS[int(k)]: int(v) for k, v in
                         df["crop_class"].value_counts().sort_index().items()},
        "split_counts": df["split"].value_counts().to_dict(),
        "n_cells": int(df["cell"].nunique()),
        "cells_per_split": {
            "train": [f"{a}_{b}" for a, b in train_cells],
            "val": [f"{a}_{b}" for a, b in val_cells],
            "test": [f"{a}_{b}" for a, b in test_cells],
        },
        "points_per_cell": {str(r.cell): {"split": r.split, "n": int(r.n)}
                            for r in cells.itertuples()},
        "test_cells_touching_train": adjacent["test_to_train"],
        "test_cells_touching_val": adjacent["test_to_val"],
        "test_to_train_min_cell_chebyshev": adjacent["test_to_train_min_cell_chebyshev"],
        "nearest_test_to_train_summary": summary(nearest_train),
        "nearest_test_to_val_summary": summary(nearest_val),
        "nearest_test_to_train": min_train,
        "nearest_test_to_val": min_val,
        "nearest_train_pairs_for_test": nearest_train,
        "note": "Spatial-group split prevents a cell from appearing in two splits; "
                "adjacent cells can still be close. Distances are great-circle "
                "between point coordinates, not field-boundary distances.",
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: report[k] for k in
                      ["n_rows", "n_cells", "split_counts", "cells_per_split",
                       "test_cells_touching_train", "test_cells_touching_val",
                       "nearest_test_to_train_summary",
                       "nearest_test_to_val_summary", "nearest_test_to_train"]},
                     indent=2))

    # ---- figure ----------------------------------------------------------
    country = _naturalearth_path()
    fig = plt.figure(figsize=(8.2, 4.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.42, 1.0], wspace=0.18)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])

    def basemap(ax):
        if country is not None:
            ax.add_patch(PathPatch(country, facecolor="#f4f4f1",
                                   edgecolor="#a8aaa6", linewidth=0.35, zorder=0))

    def draw_cells(ax, labelsize=6.2, alpha=0.65):
        for (a, b), sp in cell_split.items():
            edge = {"train": "#4477AA", "val": "#EE6677", "test": "#1f1f1f"}[sp]
            lw = 1.5 if sp == "test" else 0.7
            ax.add_patch(Rectangle((b - 0.5, a - 0.5), 1, 1, fill=False,
                                   edgecolor=edge, linewidth=lw,
                                   linestyle="-" if sp == "test" else "--",
                                   alpha=alpha, zorder=1))

    def draw_points(ax, sub, size=24):
        for sp in SPLIT_ORDER:
            for cls in sorted(sub["crop_class"].unique()):
                m = (sub["split"] == sp) & (sub["crop_class"] == cls)
                if not m.any():
                    continue
                ax.scatter(sub.loc[m, "longitude"], sub.loc[m, "latitude"],
                           s=size, marker=SPLIT_MARKERS[sp],
                           c=CLASS_COLORS[int(cls)],
                           edgecolors="white", linewidths=0.45, alpha=0.95,
                           zorder=4)
        # excluded singleton classes (Jagung and Lainnya): mark with x
        ex = sub[sub["crop_class"].isin([1, 3])]
        if len(ex):
            ax.scatter(ex["longitude"], ex["latitude"], s=size * 1.05,
                       marker="x", c=[CLASS_COLORS[int(c)] for c in ex["crop_class"]],
                       linewidths=1.1, zorder=5)

    # overview SEA
    basemap(ax0)
    draw_cells(ax0, labelsize=5.8)
    draw_points(ax0, df, size=17)
    ax0.set_xlim(94, 142)
    ax0.set_ylim(-12, 29.5)
    ax0.set_aspect(1 / np.cos(np.radians(10)))
    ax0.set_xlabel("Bujur (°)")
    ax0.set_ylabel("Lintang (°)")
    ax0.set_title("(a) Sebaran 126 titik SEA", fontsize=9.5, loc="left", fontweight="bold")

    # Thailand zoom: cells 14_100..17_100, 15_103..16_104, etc.
    zoom = df[(df["longitude"].between(99.2, 104.6))
              & (df["latitude"].between(13.4, 17.4))].copy()
    basemap(ax1)
    draw_cells(ax1, labelsize=6.2, alpha=0.8)
    draw_points(ax1, zoom, size=22)
    # annotate the nearest cross-cell test-train and test-val pairs
    if min_val and min_val["cross_cell"]:
        ax1.plot([min_val["test_lon"], min_val["nearest_lon"]],
                 [min_val["test_lat"], min_val["nearest_lat"]],
                 color="#b35806", lw=1.15, linestyle=":", zorder=3)
        ax1.annotate(f"uji-validasi {min_val['distance_km']:.1f} km",
                     xy=((min_val["test_lon"] + min_val["nearest_lon"]) / 2,
                         (min_val["test_lat"] + min_val["nearest_lat"]) / 2),
                     xytext=(101.0, 16.62), textcoords="data",
                     fontsize=7.0, fontweight="bold", color="#8a4500", zorder=6,
                     arrowprops=dict(arrowstyle="-", lw=0.6, color="#8a4500"))
    if min_train and min_train["cross_cell"]:
        ax1.plot([min_train["test_lon"], min_train["nearest_lon"]],
                 [min_train["test_lat"], min_train["nearest_lat"]],
                 color="#1f1f1f", lw=1.0, linestyle=":", zorder=3)
        ax1.annotate(f"uji-latih {min_train['distance_km']:.1f} km",
                     xy=((min_train["test_lon"] + min_train["nearest_lon"]) / 2,
                         (min_train["test_lat"] + min_train["nearest_lat"]) / 2),
                     xytext=(101.0, 14.55), textcoords="data",
                     fontsize=7.0, fontweight="bold", zorder=6,
                     arrowprops=dict(arrowstyle="-", lw=0.6, color="#1f1f1f"))
    ax1.set_xlim(99.2, 104.6)
    ax1.set_ylim(13.4, 17.4)
    ax1.set_aspect(1 / np.cos(np.radians(15.5)))
    ax1.set_xlabel("Bujur (°)")
    ax1.set_ylabel("Lintang (°)")
    ax1.set_title("(b) Perbesaran Thailand dan sel grid 1°", fontsize=9.5,
                  loc="left", fontweight="bold")

    # legends
    split_handles = [Line2D([0], [0], marker=SPLIT_MARKERS[s], color="none",
                            markerfacecolor="#555555", markeredgecolor="white",
                            markersize=7, label={"train": "Latih", "val": "Validasi",
                                                 "test": "Uji"}[s])
                     for s in SPLIT_ORDER]
    class_handles = [Line2D([0], [0], marker="o", color="none",
                            markerfacecolor=CLASS_COLORS[c], markeredgecolor="white",
                            markersize=7, label=CLASS_LABELS[c])
                     for c in [0, 2, 1, 3]]
    cell_handles = [
        Line2D([0], [0], color="#4477AA", lw=1.0, linestyle="--",
               label="Sel latih/validasi"),
        Line2D([0], [0], color="#1f1f1f", lw=1.5, linestyle="-",
               label="Sel uji"),
    ]
    leg1 = ax0.legend(handles=class_handles + split_handles, loc="lower left",
                      fontsize=6.4, ncol=2, frameon=True, framealpha=0.92,
                      borderpad=0.5, handletextpad=0.4, columnspacing=0.9)
    ax0.add_artist(leg1)
    ax0.legend(handles=cell_handles, loc="upper right", fontsize=6.2,
               frameon=True, framealpha=0.92, borderpad=0.5)
    ax0.text(0.99, 0.02,
             f"sel: {df['cell'].nunique()} | latih {len(tr)} / val {len(va)} / uji {len(te)}",
             transform=ax0.transAxes, ha="right", va="bottom", fontsize=6.4,
             color="#333333", bbox=dict(facecolor="white", alpha=0.75, edgecolor="none",
                                        pad=1.5))
    fig.suptitle("Peta 126 sampel CropHarvest di Asia Tenggara dan pembagian sel grid 1°",
                 fontsize=10.5, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.095, right=0.985, top=0.86, bottom=0.13, wspace=0.20)
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {OUT_FIG}")
    print(f"[saved] {OUT_JSON}")


if __name__ == "__main__":
    main()
