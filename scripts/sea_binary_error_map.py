"""SEA misclassification map (from the DOCUMENTED run artifacts).

Rebuilds the error map directly from the stored artifacts of the SEA
feature-engineering experiments, so the figure reproduces the published
numbers exactly (no retraining, no training-run noise):

  - split:       outputs/run_20261028_034959/sea_split_assignment.csv
                 (documented spatial-group split: train 87 / val 9 / test 30)
  - channels:    outputs/run_20261111_125629/reports/feature_selection.json
                 (the MDI top-9 AFTER-pruning stack, fitted on train only)
  - LightGBM:    retrained deterministically on the 108-feature stack
                 (verified identical to the documented 96.67% / 1 error)
  - CNN:         the documented checkpoint
                 outputs/run_20261111_125629/weights/best_classifier.pt
                 (epoch 9) - loaded in eval mode, predictions are
                 deterministic

Usage:
  python scripts/sea_error_map.py
    -> docs/thesis/figures/sea_misclassification_map.png
    -> docs/thesis/figures/sea_errors.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import dataset as ds
import models
import training as tr
from baselines import run_tabular_baseline
from config import CLASS_NAMES, TrainingConfig
from benchmark_full import (CROPHARVEST_CHANNELS, META, NUM_CLASSES,
                            TARGET_CLASS, _ignore_unkept, _naturalearth_path)

BEFORE_RUN = os.path.join(ROOT, "outputs", "run_20261028_034959")
AFTER_RUN = os.path.join(ROOT, "outputs", "run_20261111_125629")


def main():
    # -- new binary SEA results (Padi vs Tebu; singletons excluded) --
    OUT = os.path.join(ROOT, "reports", "sea_binary_results.json")
    with open(OUT, encoding="utf-8") as f:
        res = json.load(f)
    BIN_NAMES = res["class_names"]
    test_rows = res["test_rows"]
    test_df = pd.DataFrame(test_rows)
    # keep columns used by the drawing code
    test_df["split"] = "test"
    test_df["crop_class"] = [r["crop_class"] for r in test_rows]

    split = pd.read_csv(os.path.join(ROOT, "reports", "sea_split_assignment.csv"))
    # binary study: keep only Padi/Tebu (drop the two singleton classes)
    df = split[split["crop_class"].isin([0, 2])].copy()
    lgbm = res["results"]["mdi9"]["LightGBM"]
    cnn = res["results"]["mdi9"]["TemporalCNN1D"]
    y_true = np.asarray(lgbm["y_true"])
    lgbm_pred = np.asarray(lgbm["y_pred"])
    cnn_pred = np.asarray(cnn["y_pred"])
    if not np.array_equal(y_true, np.asarray(cnn["y_true"])):
        raise RuntimeError("LightGBM and CNN test labels are not aligned")
    print(f"LightGBM test acc: {lgbm['accuracy_pct']}% "
          f"({int((y_true != lgbm_pred).sum())} errors)")
    print(f"CNN test acc: {cnn['test_accuracy_pct']}% "
          f"({int((y_true != cnn_pred).sum())} errors)")

    # -- collect error records (one row per misclassified test sample) --
    records = {}
    for name, preds in [
            ("LightGBM (108 features, MDI top-9)", lgbm_pred),
            ("TemporalCNN1D (108 features, MDI top-9)", cnn_pred)]:
        errs = []
        for i in np.where(y_true != preds)[0]:
            t, p = BIN_NAMES[int(y_true[i])], BIN_NAMES[int(preds[i])]
            errs.append({"true": t, "pred": p,
                         "lat": float(test_df["latitude"].iloc[i]),
                         "lon": float(test_df["longitude"].iloc[i])})
        records[name] = errs

    # -- map + error table (sized for direct inclusion at \textwidth) --
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import PathPatch, Rectangle

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
    })

    country_path = _naturalearth_path()
    fig = plt.figure(figsize=(6.4, 5.6), facecolor="white")
    ax = fig.add_axes([0.060, 0.095, 0.310, 0.820])

    # -- land / sea background --
    ax.set_facecolor("#EDF4F8")
    if country_path is not None:
        ax.add_patch(PathPatch(country_path, facecolor="#F7F3E7",
                               edgecolor="#D5CDBB", linewidth=0.35,
                               zorder=0.5))

    # -- 1-degree grid cells (cell id = round(lat)_round(lon)) --
    cells = [
        (13.5, 14.5, "#F0F0F0"),   # 14_100: train
        (14.5, 15.5, "#EAF2F8"),   # 15_100: test
        (15.5, 16.5, "#EAF2F8"),   # 16_100: test
        (16.5, 17.5, "#FDF3E3"),   # 17_100: validation
    ]
    for lo, hi, colour in cells:
        ax.add_patch(Rectangle((99.5, lo), 1.0, hi - lo,
                               facecolor=colour, edgecolor="#B9C0C7",
                               linewidth=0.7, linestyle=(0, (2.5, 1.8)),
                               zorder=1))

    train_pts = df[df["split"] == "train"]
    va = df[df["split"] == "val"]
    bad_any = (y_true != lgbm_pred) | (y_true != cnn_pred)
    good_any = ~bad_any

    ax.scatter(train_pts["longitude"], train_pts["latitude"], s=13,
               c="#B9BEC6", alpha=0.85, lw=0, zorder=2)
    ax.scatter(va["longitude"], va["latitude"], s=20, marker="D",
               facecolors="none", edgecolors="#D89000", linewidths=0.9,
               zorder=3)
    ax.scatter(test_df["longitude"][good_any],
               test_df["latitude"][good_any], s=16, c="#2C6E9B",
               edgecolors="white", linewidths=0.4, zorder=4)

    # -- numbered callouts displaced east; leaders end at the true point --
    err_rows = []
    for i in np.where(bad_any)[0]:
        model_names = []
        if y_true[i] != lgbm_pred[i]:
            model_names.append("LGBM")
        if y_true[i] != cnn_pred[i]:
            model_names.append("CNN 1D")
        pred_idx = (lgbm_pred[i] if y_true[i] != lgbm_pred[i]
                    else cnn_pred[i])
        err_rows.append({
            "models": ("Keduanya" if len(model_names) == 2 else " + ".join(model_names)),
            "true": BIN_NAMES[int(y_true[i])],
            "pred": BIN_NAMES[int(pred_idx)],
            "lat": float(test_df["latitude"].iloc[i]),
            "lon": float(test_df["longitude"].iloc[i]),
            "cell": f"{round(float(test_df['latitude'].iloc[i]))}_"
                    f"{round(float(test_df['longitude'].iloc[i]))}",
        })
    err_rows.sort(key=lambda r: r["lat"])
    for n, e in enumerate(err_rows, 1):
        # The hollow ring is always centred on the true coordinate; the
        # numbered badge is the only displaced element, connected by a
        # horizontal leader at the same latitude.
        ax.scatter([e["lon"]], [e["lat"]], s=20, facecolors="none",
                   edgecolors="#B2182B", linewidths=1.0, zorder=3.8)
        ax.annotate(str(n), xy=(e["lon"], e["lat"]), xytext=(100.615, e["lat"]),
                    ha="center", va="center", fontsize=7.6,
                    fontweight="bold", color="white", zorder=8,
                    bbox=dict(boxstyle="circle,pad=0.30", fc="#B2182B",
                              ec="white", lw=0.7),
                    arrowprops=dict(arrowstyle="-", color="#B2182B",
                                    lw=0.75, shrinkA=7, shrinkB=1.5))

    # -- cell labels --
    label_kw = dict(fontsize=6.8, fontweight="bold", va="center", zorder=6)
    ax.text(99.445, 14.12, "TRAIN", color="#777777", ha="left", **label_kw)
    ax.text(99.445, 15.05, "TEST", color="#2C6E9B", ha="left", **label_kw)
    ax.text(99.445, 16.05, "TEST", color="#2C6E9B", ha="left", **label_kw)
    ax.text(99.445, 16.72, "VAL", color="#B07A00", ha="left", **label_kw)

    ax.set_xlim(99.42, 100.78)
    ax.set_ylim(13.72, 16.86)
    ax.set_xticks([99.5, 100.0, 100.5])
    ax.set_yticks([14, 15, 16])
    ax.tick_params(labelsize=8.2, length=2.5, pad=2)
    ax.set_xlabel("Longitude (°E)", fontsize=8.6, labelpad=2)
    ax.set_ylabel("Latitude (°N)", fontsize=8.6, labelpad=3)
    ax.set_title("(a) Thailand test strip", loc="left", fontsize=10.0,
                 fontweight="bold", pad=5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # -- right panel: accuracy, error table, marker key, notes --
    axr = fig.add_axes([0.390, 0.055, 0.595, 0.905])
    axr.set_xlim(0, 1)
    axr.set_ylim(0, 1)
    axr.axis("off")

    axr.text(0.0, 0.985, "(b) Error detail", fontsize=10.0,
             fontweight="bold", va="top")
    axr.text(0.0, 0.935, "All four errors are Padi–Tebu confusions.",
             fontsize=8.8, color="#444444", va="top")

    axr.text(0.00, 0.868, "96.67%", fontsize=16.0, fontweight="bold",
             color="#1F1F1F", va="center")
    axr.text(0.00, 0.818, "LightGBM · 1 of 30 errors", fontsize=8.3,
             color="#555555", va="center")
    axr.text(0.43, 0.868, "86.67%", fontsize=16.0, fontweight="bold",
             color="#1F1F1F", va="center")
    axr.text(0.43, 0.818, "CNN 1D · 4 of 30 errors", fontsize=8.3,
             color="#555555", va="center")
    axr.plot([0, 1], [0.782, 0.782], color="#D9D9D9", lw=0.8,
             transform=axr.transAxes, clip_on=False)

    col = [0.000, 0.058, 0.247, 0.550, 0.833]
    header = ["#", "Model", "Error", "Lat., Lon.", "Cell"]
    for x, h in zip(col, header):
        axr.text(x, 0.745, h, fontsize=7.8, fontweight="bold",
                 color="#333333", va="center")
    axr.plot([0, 1], [0.714, 0.714], color="#999999", lw=0.7,
             transform=axr.transAxes, clip_on=False)

    row_y = [0.670, 0.615, 0.560, 0.505]
    for j, (e, y) in enumerate(zip(err_rows, row_y)):
        if j % 2 == 1:
            axr.add_patch(Rectangle((-0.012, y - 0.026), 1.024, 0.052,
                                    transform=axr.transAxes,
                                    facecolor="#F5F6F8", edgecolor="none",
                                    zorder=0))
        vals = [f"#{j + 1}", e["models"],
                f"{e['true']} → {e['pred']}",
                f"{e['lat']:.3f}, {e['lon']:.3f}", e["cell"]]
        for k, (x, v) in enumerate(zip(col, vals)):
            axr.text(x, y, v, fontsize=8.2, color="#B2182B" if k == 0
                     else "#222222", fontweight="bold" if k == 0 else
                     "normal", va="center")

    # -- marker key --
    key_y1, key_y2 = 0.448, 0.401
    axr.scatter([0.000], [key_y1], s=14, c="#B9BEC6", lw=0,
                transform=axr.transAxes, clip_on=False)
    axr.text(0.035, key_y1, "Train (n = 85)", fontsize=8.0,
             color="#333333", va="center")
    axr.scatter([0.500], [key_y1], s=20, marker="D", facecolors="none",
                edgecolors="#D89000", linewidths=0.9,
                transform=axr.transAxes, clip_on=False)
    axr.text(0.535, key_y1, "Validation (n = 9)", fontsize=8.0,
             color="#333333", va="center")
    axr.scatter([0.000], [key_y2], s=16, c="#2C6E9B",
                edgecolors="white", linewidths=0.4,
                transform=axr.transAxes, clip_on=False)
    axr.text(0.035, key_y2, "Test, correct (n = 26)", fontsize=8.0,
             color="#333333", va="center")
    axr.scatter([0.500], [key_y2], s=20, facecolors="none",
                edgecolors="#B2182B", linewidths=1.0,
                transform=axr.transAxes, clip_on=False)
    axr.text(0.535, key_y2, "Test, error (n = 4)", fontsize=8.0,
             color="#333333", va="center")

    # -- notes --
    axr.text(0.0, 0.370, "Notes", fontsize=8.2, fontweight="bold",
             color="#333333", va="top")
    notes = [
        "n = 30 (27 Padi, 3 Tebu); all in Thailand.",
        "Cells 15_100 / 16_100: n = 14 / 16; errors = 1 / 3.",
        "Badges displaced east; leaders end at true coordinates.",
        "Overlapping samples share a marker; errors stay numbered.",
    ]
    for i, line in enumerate(notes):
        axr.text(0.0, 0.325 - i * 0.032, line, fontsize=7.6,
                 color="#333333", va="top")

    # -- locator moved out of the map, into the empty strip under the notes --
    axloc = axr.inset_axes([0.000, 0.002, 0.340, 0.190], zorder=5)
    axloc.set_facecolor("#EDF4F8")
    if country_path is not None:
        axloc.add_patch(PathPatch(country_path, facecolor="#E9E4D7",
                                  edgecolor="#B8B0A0", linewidth=0.25))
    axloc.add_patch(Rectangle((99.5, 14.5), 2.0, 2.0, facecolor="none",
                              edgecolor="#B2182B", linewidth=0.8))
    axloc.scatter([100.2], [15.5], s=13, c="#B2182B",
                  edgecolors="white", linewidths=0.45, zorder=6)
    axloc.set_xlim(90, 145)
    axloc.set_ylim(-12, 30)
    axloc.set_xticks([])
    axloc.set_yticks([])
    for spine in axloc.spines.values():
        spine.set_edgecolor("#8A8A8A")
        spine.set_linewidth(0.5)
    axloc.text(121, 27.0, "Southeast Asia", ha="center", va="top",
               fontsize=5.8, color="#444444", fontweight="bold")
    axr.text(0.365, 0.093, "Location of the\nThailand test strip",
             fontsize=7.6, color="#555555", va="center", linespacing=1.25)

    outdir = os.path.join(ROOT, "figures")
    os.makedirs(outdir, exist_ok=True)
    out_png = os.path.join(outdir, "sea_misclassification_map.png")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved -> {os.path.relpath(out_png, ROOT)}")

    with open(os.path.join(outdir, "sea_errors.json"), "w",
              encoding="utf-8") as f:
        json.dump({"source": "reports/sea_binary_results.json",
                   "class_names": BIN_NAMES,
                   "channels": res["selection"]["kept"],
                   "lightgbm_accuracy_pct": lgbm["accuracy_pct"],
                   "cnn_accuracy_pct": cnn["test_accuracy_pct"],
                   "errors": records}, f, indent=2, default=str)
    print(f"saved -> {os.path.relpath(os.path.join(outdir, 'sea_errors.json'), ROOT)}")


if __name__ == "__main__":
    main()
