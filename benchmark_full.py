"""Global CropHarvest benchmark: feature-engineering approaches x model suite.

Runs the ENTIRE mapped CropHarvest table (~40k rows: every label with a
mapped crop class plus every other labelled crop - the cached CSV is rebuilt
uncapped via `python cropharvest_data.py --other-samples 50000 --force`)
through 6 feature-engineering approaches and 5 models, plus a dedicated
SpectralTemporalCNN2D experiment on the complete feature set:

  FE approaches (feature_engineering.py):
    baseline   - all 18 channels x 12 months = 216 features (no reduction)
    mdi9       - top-9 channels by Random-Forest MDI, fitted on TRAIN only
    variance9  - top-9 channels by standardised variance, TRAIN only
    indices    - baseline + NDWI/LSWI/NDRE/EVI spectral indices (22 channels)
    sar        - baseline + VV-VH dB ratio + VH-VV difference channels and
                 8 annual radar statistics (literature-inspired)
    collapse   - 'no time info': each channel collapses to annual
                 mean/std/min/max (72 static features; CNN not applicable)

  Models: LightGBM, XGBoost, RandomForest, ExtraTrees (baselines.py),
          TemporalCNN1D (models.CropClassifier), and on the unreduced stack
          SpectralTemporalCNN2D (models.CropClassifier2D).

All learned quantities (selection scores, medians, normalisation) are fitted
on the train split only. Metrics are reported globally and stratified by
geographical region of the TEST samples.

Usage:
  python benchmark_full.py                     # full run (hours on CPU)
  python benchmark_full.py --quick 1500        # end-to-end smoke test
  python benchmark_full.py --report-only outputs/benchmark_full_<ts>/results.json
                                               # write the Markdown report + map
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import torch

from config import (CLASS_NAMES, CROPHARVEST_CHANNELS, MONTHS, NUM_CLASSES,
                    TARGET_CLASS, TrainingConfig)
import cropharvest_data as ch
import dataset as ds
import feature_engineering as fe
import baselines as bl
import training as tr
from models import CropClassifier, CropClassifier2D

DEFAULT_CSV = os.path.join(ROOT, "data", "cropharvest",
                           "cropharvest_features_o50000_s42.csv")  # uncapped: entire mapped dataset
META = ch.META_COLS + [ch.RAW_LABEL_COL]
TREE_MODELS = ("lightgbm", "xgboost", "rf", "extratrees")
MODEL_LABELS = {"lightgbm": "LightGBM", "xgboost": "XGBoost",
                "rf": "RandomForest", "extratrees": "ExtraTrees"}

# ordered, disjoint region predicates (first match wins)
REGIONS = {
    "americas": lambda lat, lon: lon < -30 and -56 <= lat <= 75,
    "europe": lambda lat, lon: -12 <= lon <= 45 and 35 <= lat <= 72,
    "africa": lambda lat, lon: -20 <= lon <= 55 and -35 <= lat <= 38,
    "asia": lambda lat, lon: 55 < lon <= 150 and -11 <= lat <= 60,
    "oceania": lambda lat, lon: 110 <= lon <= 180 and -50 <= lat <= -10,
}
REGION_BBOX = {
    "americas": (-170, -30, -56, 75), "europe": (-12, 45, 35, 72),
    "africa": (-20, 55, -35, 38), "asia": (55, 150, -11, 60),
    "oceania": (110, 180, -50, -10),
}


def region_of(lat, lon):
    for name, pred in REGIONS.items():
        if pred(lat, lon):
            return name
    return "other"


def _discover(df, channels):
    temporal, static, found = ds.discover_feature_columns(
        df, channels=list(channels), ignore_cols=META)
    return temporal, static, found


def _ignore_unkept(full_channels, kept):
    return [f"{c}_{m}" for c in full_channels if c not in kept for m in MONTHS]


# ---------------------------------------------------------------------------
# FE builders - each: build(df, state) -> (df, channels, meta)
# 'state' is shared across the three splits so everything fitted is
# train-only (the first call is always the train split).
# ---------------------------------------------------------------------------

def _fe_baseline(df, state, config):
    return df, list(CROPHARVEST_CHANNELS), {
        "desc": "complete baseline: all 18 channels x 12 months (216 features)",
        "cloud_interp": "median"}


def _fe_mdi9(df, state, config):
    if "channels" not in state:
        temporal, static, _ = _discover(df, CROPHARVEST_CHANNELS)
        y = df[TARGET_CLASS].to_numpy()
        kept, report = fe.select_channels(
            df, y, temporal, static, list(CROPHARVEST_CHANNELS),
            "importance:9", config.seed)
        state.update(channels=kept, selection_report=report)
    return df, state["channels"], {
        "desc": "top-9 channels by Random-Forest MDI (400 trees, train only)",
        "cloud_interp": "median"}


def _fe_variance9(df, state, config):
    if "channels" not in state:
        temporal, static, _ = _discover(df, CROPHARVEST_CHANNELS)
        x = fe._train_matrix(df, temporal, static)
        scores = fe.variance_scores(x, list(CROPHARVEST_CHANNELS))
        kept = sorted(scores, key=scores.get, reverse=True)[:9]
        state.update(channels=kept, selection_report={
            "method": "variance", "criteria": "top-9 channels by standardised "
                                              "variance (train only)",
            "scores": {c: round(v, 6) for c, v in scores.items()},
            "kept": kept,
            "dropped": [c for c in CROPHARVEST_CHANNELS if c not in kept]})
    return df, state["channels"], {
        "desc": "top-9 channels by standardised variance (train only)",
        "cloud_interp": "median"}


def _fe_indices(df, state, config):
    out, channels = fe.add_spectral_indices(df, list(CROPHARVEST_CHANNELS))
    return out, channels, {
        "desc": "baseline + NDWI (McFeeters 1996), LSWI (Xiao et al. 2005), "
                "NDRE (Barnes et al. 2000), EVI (Huete et al. 2002)",
        "cloud_interp": "median"}


def _fe_sar(df, state, config):
    out, channels = fe.add_sar_features(df, list(CROPHARVEST_CHANNELS))
    return out, channels, {
        "desc": "baseline + VV-VH dB ratio and VH-VV difference channels + "
                "8 annual VV/VH statistics (radar engineering), "
                "linear cloud-gap interpolation (no-op: CropHarvest composites "
                "are cloud-free)",
        "cloud_interp": "linear"}


def _fe_collapse(df, state, config):
    out, channels = fe.temporal_collapse(df, list(CROPHARVEST_CHANNELS))
    return out, channels, {
        "desc": "'no time info': annual mean/std/min/max per channel "
                "(72 static features; no temporal axis, CNN not applicable)",
        "cloud_interp": "median"}


FE_BUILDERS = {
    "baseline": _fe_baseline, "mdi9": _fe_mdi9, "variance9": _fe_variance9,
    "indices": _fe_indices, "sar": _fe_sar, "collapse": _fe_collapse,
}


def metrics_on(y_true, y_pred):
    return {
        "n": int(len(y_true)),
        "accuracy_pct": round(float(accuracy_score(y_true, y_pred)) * 100, 2),
        "macro_f1_pct": round(float(f1_score(y_true, y_pred, average="macro",
                                             zero_division=0)) * 100, 2),
        "classes_present": sorted(set(y_true.tolist()) | set(y_pred.tolist())),
    }


def region_metrics(preds, y_true, test_df):
    out = {}
    lat = test_df["latitude"].to_numpy()
    lon = test_df["longitude"].to_numpy()
    for name in list(REGIONS) + ["other"]:
        m = np.array([region_of(la, lo) == name for la, lo in zip(lat, lon)])
        if m.sum() > 0:
            out[name] = metrics_on(y_true[m], preds[m])
        else:
            out[name] = {"n": 0}
    return out


def run_trees(train_df, test_df, config, feature_cols, tag, results, log):
    for name in TREE_MODELS:
        t0 = time.time()
        res, _ = bl.run_tabular_baseline(train_df, test_df, config,
                                         feature_cols, name)
        y_true = np.array(res["y_true"]); y_pred = np.array(res["y_pred"])
        row = {"global": metrics_on(y_true, y_pred),
               "regions": region_metrics(y_pred, y_true, test_df),
               "seconds": round(time.time() - t0, 1)}
        results[tag][MODEL_LABELS[name]] = row
        log(f"{tag}/{MODEL_LABELS[name]}: acc {row['global']['accuracy_pct']}% "
            f"| F1 {row['global']['macro_f1_pct']}% ({row['seconds']}s)")


def run_cnn(train_df, val_df, test_df, config, channels, tag, results, log,
            device, model_cls=CropClassifier, model_label="TemporalCNN1D",
            ckpt_dir="."):
    ignore = META + _ignore_unkept(CROPHARVEST_CHANNELS, channels)
    train_dl, val_dl, test_dl, train_ds = ds.build_dataloaders(
        train_df, val_df, test_df, config, "classification",
        channels=channels, ignore_cols=ignore)
    model = model_cls(config, len(train_ds.channels), train_ds.n_static,
                      NUM_CLASSES).to(device)
    criterion, _ = tr.build_loss_fn(config, "classification", train_ds.y)
    tr.set_seed(config.seed)
    ckpt = os.path.join(ckpt_dir, f"ckpt_{tag}.pt")
    t0 = time.time()
    tr.train_model(model, train_dl, val_dl, criterion, "classification",
                   config, device, ckpt)
    met = tr.evaluate_final(model, test_dl, "classification", device)
    preds = tr.predict(model, test_dl.dataset, device)
    y_true = test_dl.dataset.y
    row = {"global": {"n": int(len(y_true)),
                      "accuracy_pct": met["test_accuracy_pct"],
                      "macro_f1_pct": met["macro_f1_pct"],
                      "classes_present": sorted(set(y_true.tolist()) |
                                                set(preds.tolist()))},
           "regions": region_metrics(preds, y_true, test_df),
           "seconds": round(time.time() - t0, 1),
           "best_epoch": None}
    results[tag][model_label] = row
    log(f"{tag}/CNN: acc {row['global']['accuracy_pct']}% "
        f"| F1 {row['global']['macro_f1_pct']}% ({row['seconds']}s)")
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--epochs", type=int, default=60,
                    help="CNN epoch cap (early stopping usually stops sooner)")
    ap.add_argument("--fe", default="all",
                    help="comma-separated FE approaches or 'all'")
    ap.add_argument("--quick", type=int, default=0,
                    help="subsample N rows + 1 epoch (end-to-end smoke test)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch", type=int, default=128, help="CNN batch size")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--report-only", default=None,
                    help="write the report + map from a results.json")
    args = ap.parse_args()

    if args.report_only:
        write_report(args.report_only)
        return

    device = tr.resolve_device(args.device)
    df = pd.read_csv(args.csv)
    df = df[df[TARGET_CLASS].isin(range(NUM_CLASSES))].reset_index(drop=True)
    if args.quick:
        rng = np.random.default_rng(42)
        df = df.iloc[rng.choice(len(df), size=min(args.quick, len(df)),
                                replace=False)].reset_index(drop=True)

    config = TrainingConfig(
        seed=42, batch_size=args.batch,
        epochs=(1 if args.quick else args.epochs),
        early_stop_patience=8, lr_patience=6, min_class_coverage=5,
        baseline="lightgbm", loss="focal")
    outdir = args.outdir or os.path.join(
        ROOT, "outputs", f"benchmark_full_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(outdir, exist_ok=True)
    os.makedirs(os.path.join(outdir, "weights"), exist_ok=True)

    def log(msg):
        print(f"[benchmark] {msg}", flush=True)

    log(f"rows: {len(df)} | classes: {df[TARGET_CLASS].value_counts().sort_index().to_dict()} "
        f"| device: {device}")
    groups = ch.spatial_grid_groups(df)
    train_df, val_df, test_df, split_info = ds.train_val_test_split_grouped(
        df, groups=groups, config=config)
    log(f"split: {split_info.get('split_type')} "
        f"({split_info.get('attempts', '?')} attempts) | train {len(train_df)} "
        f"/ val {len(val_df)} / test {len(test_df)}")

    fe_list = list(FE_BUILDERS) if args.fe == "all" else \
        [f.strip() for f in args.fe.split(",")]
    results = {
        "meta": {
            "csv": os.path.relpath(args.csv, ROOT), "rows": int(len(df)),
            "classes": {CLASS_NAMES[k]: int(v) for k, v in
                        df[TARGET_CLASS].value_counts().sort_index().items()},
            "n_source_datasets": int(df["source_dataset"].nunique()),
            "seed": config.seed, "epochs_cap": config.epochs,
            "quick": bool(args.quick), "split": split_info,
            "regions": {k: list(v) for k, v in REGION_BBOX.items()},
            "date": time.strftime("%Y-%m-%d"),
        },
        "fe": {}, "results": {},
    }

    for fe_name in fe_list:
        log(f"=== FE approach: {fe_name} ===")
        state = {}
        t0 = time.time()
        train_f, chans, meta = FE_BUILDERS[fe_name](train_df, state, config)
        val_f, _, _ = FE_BUILDERS[fe_name](val_df, state, config)
        test_f, _, _ = FE_BUILDERS[fe_name](test_df, state, config)
        extra = _ignore_unkept(CROPHARVEST_CHANNELS, chans)
        temporal, static, _ = ds.discover_feature_columns(
            train_f, channels=list(chans), ignore_cols=META + extra)
        feature_cols = temporal + static
        meta.update({"channels": list(chans),
                     "n_features": len(feature_cols),
                     "n_temporal": len(temporal), "n_static": len(static)})
        if "selection_report" in state:
            meta["selection_report"] = state["selection_report"]
        results["fe"][fe_name] = meta
        results["results"][fe_name] = {}
        log(f"{fe_name}: {len(chans)} channels | {len(feature_cols)} features "
            f"({len(temporal)} temporal + {len(static)} static)")

        cfg = config
        if meta["cloud_interp"] != "median":
            cfg = TrainingConfig(**{**config.to_dict(),
                                    "cloud_interp": meta["cloud_interp"]})
        run_trees(train_f, test_f, cfg, feature_cols, fe_name,
                  results["results"], log)
        if len(chans) > 0:
            run_cnn(train_f, val_f, test_f, cfg, chans, fe_name,
                    results["results"], log, device,
                    ckpt_dir=os.path.join(outdir, "weights"))
        else:
            results["results"][fe_name]["TemporalCNN1D"] = {
                "n/a": "no temporal axis after collapse"}
        log(f"{fe_name} total: {round(time.time() - t0, 1)}s")

    # dedicated 2D spectral-temporal CNN on the complete, unreduced stack
    log("=== dedicated: SpectralTemporalCNN2D on the complete stack ===")
    state = {}
    train_f, chans, _ = FE_BUILDERS["baseline"](train_df, state, config)
    val_f, _, _ = FE_BUILDERS["baseline"](val_df, state, config)
    test_f, _, _ = FE_BUILDERS["baseline"](test_df, state, config)
    results["results"]["cnn2d"] = {}
    run_cnn(train_f, val_f, test_f, config, chans, "cnn2d",
            results["results"], log, device, model_cls=CropClassifier2D,
            model_label="SpectralTemporalCNN2D",
            ckpt_dir=os.path.join(outdir, "weights"))

    out_json = os.path.join(outdir, "results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1, default=str)
    log(f"results -> {out_json}")
    log("done. generate the report with: "
        f"python benchmark_full.py --report-only {out_json}")


# ---------------------------------------------------------------------------
# report + commodity map
# ---------------------------------------------------------------------------

CLASS_COLORS = {"Rice": "#4477AA", "Corn": "#EE6677",
                "Sugarcane": "#228833", "Other": "#AA3377"}

NE_URL = ("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/"
          "master/geojson/ne_110m_admin_0_countries.geojson")
NE_PATH = os.path.join(ROOT, "data", "naturalearth",
                       "ne_110m_admin_0_countries.geojson")


def _naturalearth_path():
    """Matplotlib Path of Natural Earth 110m admin-0 polygons (public-domain
    world/country boundaries), used as the commodity map's background.

    Downloads the GeoJSON on first use (cached under data/naturalearth/) and
    degrades gracefully to None offline, so the map still renders without
    country outlines rather than failing. Pure matplotlib + stdlib json -
    no cartopy/geopandas dependency."""
    if not os.path.exists(NE_PATH):
        try:
            import urllib.request
            os.makedirs(os.path.dirname(NE_PATH), exist_ok=True)
            urllib.request.urlretrieve(NE_URL, NE_PATH)
        except Exception as exc:
            print(f"[report] WARNING: could not download Natural Earth "
                  f"boundaries ({exc}); drawing map without country outlines")
            return None
    try:
        from matplotlib.path import Path
        with open(NE_PATH, encoding="utf-8") as f:
            gj = json.load(f)
        verts, codes = [], []
        for feat in gj["features"]:
            geom = feat.get("geometry") or {}
            gtype = geom.get("type")
            if gtype == "Polygon":
                polys = [geom["coordinates"]]
            elif gtype == "MultiPolygon":
                polys = geom["coordinates"]
            else:
                continue
            for poly in polys:
                for ring in poly:
                    v = [(float(x), float(y)) for x, y in ring]
                    if len(v) < 3:
                        continue
                    verts.extend(v)
                    codes += [Path.MOVETO] + [Path.LINETO] * (len(v) - 2) \
                        + [Path.CLOSEPOLY]
        return Path(np.asarray(verts), np.asarray(codes))
    except Exception as exc:
        print(f"[report] WARNING: could not read Natural Earth boundaries "
              f"({exc}); drawing map without country outlines")
        return None


def make_commodity_map(df, outpath):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, PathPatch

    country_path = _naturalearth_path()
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.8))
    panels = [("global", None)] + [(r, REGION_BBOX[r]) for r in REGIONS]
    order = ["Other", "Sugarcane", "Corn", "Rice"]     # rare classes on top
    for ax, (name, bbox) in zip(axes.flat, panels):
        if country_path is not None:
            # one PathPatch per axes (an artist cannot be shared); the panel
            # xlim/ylim clip the full world outline to each region's extent
            ax.add_patch(PathPatch(country_path, facecolor="#f2f3f2",
                                   edgecolor="#9aa0a6", linewidth=0.3,
                                   zorder=0.9))
        sub = df if name == "global" else df[
            [region_of(la, lo) == name
             for la, lo in zip(df["latitude"], df["longitude"])]]
        for cls in order:
            m = sub["crop_class"] == CLASS_NAMES.index(cls)
            ax.scatter(sub["longitude"][m], sub["latitude"][m], s=4,
                       c=CLASS_COLORS[cls], alpha=0.65, lw=0,
                       zorder=3,
                       label=cls if name == "global" else None)
        if bbox:
            ax.set_xlim(bbox[0], bbox[1]); ax.set_ylim(bbox[2], bbox[3])
            for rn, rb in REGION_BBOX.items():
                if rn != name:
                    continue
        ax.set_title(f"{name.capitalize()}  (n = {len(sub)})", fontsize=11)
        ax.grid(alpha=0.25, lw=0.5)
        ax.set_xticks([]); ax.set_yticks([])
    handles = [Patch(color=c, label=cls) for cls, c in CLASS_COLORS.items()]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               title="Commodity class  (Other = wheat, cotton, cassava, "
                     "soybean, millet, ...)", fontsize=10)
    fig.suptitle("CropHarvest commodity distribution - full mapped dataset "
                 "(n = %d, 4-class schema)" % len(df), fontsize=13, y=0.98)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[report] commodity map -> {outpath}")


def _fmt_cell(row, model):
    g = row["global"]
    return f"{g['accuracy_pct']:.2f} / {g['macro_f1_pct']:.2f}"


def _region_table(results, fe_name):
    lines = []
    rows = results["results"][fe_name]
    models = [m for m in rows if rows[m].get("global") is not None]
    header = ("| Region | n | " + " | ".join(f"{m} acc / F1" for m in models)
              + " |")
    lines += [header, "|---:|---:|" + "---:|" * len(models)]
    region_names = list(REGIONS) + ["other"]
    for reg in region_names:
        n = None
        for m in models:
            r = rows[m]["regions"].get(reg, {"n": 0})
            n = r["n"]
            if n > 0:
                break
        if n is None or n == 0:
            continue
        cells = []
        for m in models:
            r = rows[m]["regions"].get(reg, {})
            cells.append(f"{r['accuracy_pct']:.2f} / {r['macro_f1_pct']:.2f}"
                         if r.get("n") else "-")
        lines.append(f"| {reg} | {n} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(results_json):
    import shutil
    with open(results_json, encoding="utf-8") as f:
        R = json.load(f)
    meta = R["meta"]
    outdir = os.path.dirname(results_json)
    figdir = os.path.join(ROOT, "reports", "figures")
    os.makedirs(figdir, exist_ok=True)
    df = pd.read_csv(os.path.join(ROOT, meta["csv"]))
    df = df[df[TARGET_CLASS].isin(range(NUM_CLASSES))]
    make_commodity_map(df, os.path.join(figdir, "commodity_map_full.png"))
    archive = os.path.join(ROOT, "reports", "benchmark_full_results.json")
    shutil.copy(results_json, archive)
    print(f"[report] results archived -> {os.path.relpath(archive, ROOT)}")

    fe_names = list(R["results"])
    fe_names = [f for f in fe_names if f != "cnn2d"]
    L = []
    L += ["# Full-Dataset Benchmark: Feature Engineering x Model Suite",
          "",
          f"Generated {meta['date']} (reproduce: `python benchmark_full.py`; "
          f"seed {meta['seed']}, epoch cap {meta['epochs_cap']}). Raw numbers: "
          f"`reports/benchmark_full_results.json`.",
          "",
          f"**Dataset.** {meta['rows']} CropHarvest samples (every row with a "
          f"mapped 4-class label: "
          + ", ".join(f"{k} {v}" for k, v in meta['classes'].items())
          + f"; {meta['n_source_datasets']} source datasets). The 4-class "
          f"schema is the pipeline's four-class schema - wheat, cotton, "
          f"cassava, soybean etc. fall inside **Other** (see the commodity "
          f"map for the spatial distribution). Split: "
          f"{meta['split'].get('split_type')} ({meta['split'].get('attempts')} "
          f"attempts) - spatially grouped by ~1-degree grid cells so no cell "
          f"is shared between splits.",
          "",
          "**Metrics.** Accuracy and active-class macro-F1 (sklearn macro over "
          "classes present in y_true/y_pred, zero_division=0), on the test "
          "split globally and stratified by the region of the test samples. "
          "All learned quantities (MDI/variance scores, medians, channel "
          "normalisation) are fitted on the train split only.",
          "",
          "## 1. Full comparison matrix (global test set)",
          "",
          "acc / macro-F1 per cell (%).",
          ""]
    models = sorted({m for f in fe_names for m in R["results"][f]})
    hdr = ("| FE approach | features | " +
           " | ".join(f"{m}<br>acc / F1" for m in models) + " |")
    L += [hdr, "|---|---:|" + "---:|" * len(models)]
    for f in fe_names:
        meta_f = R["fe"][f]
        cells = []
        for m in models:
            r = R["results"][f].get(m, {})
            cells.append(_fmt_cell(r, m) if r.get("global") else "-")
        L.append(f"| {f} | {meta_f['n_features']} | " + " | ".join(cells) + " |")
    L += ["", "## 2. Dedicated 2D spectral-temporal CNN (complete stack)",
          "",
          "`SpectralTemporalCNN2D` (models.py) convolves a 2D kernel over the "
          "spectral-temporal plane [B, 1, 18, 12] on the **unreduced** stack:",
          "",
          "| Model | Accuracy | Active-Class Macro-F1 |",
          "|---|---:|---:|"]
    for m in sorted(R["results"]["cnn2d"]):
        r = R["results"]["cnn2d"][m]
        if r.get("global"):
            L.append(f"| {m} | {r['global']['accuracy_pct']:.2f} | "
                     f"{r['global']['macro_f1_pct']:.2f} |")
    L += ["",
          "## 3. Regional breakdown (test samples stratified by region)",
          "",
          "acc / macro-F1 per cell (%); `n` = test samples of the region."]
    for f in fe_names:
        L += ["", f"### {f} - {R['fe'][f]['desc']}", ""]
        L += [_region_table(R, f)]
    L += ["", "## 4. Methodology & scientific justification", ""]
    L += [_METHODOLOGY]
    L += ["", "## 5. Caveats", ""]
    L += ["- The CropHarvest S2 stack is **Level-1C top-of-atmosphere**"
          " reflectance; the spectral indices (NDWI/LSWI/NDRE/EVI) are applied "
          "with the standard surface-reflectance formulas as commonly done on "
          "TOA inputs, but absolute index values should not be compared to "
          "surface-reflectance products.",
          "- CropHarvest monthly composites are **cloud-free by construction** "
          "(least-cloudy-pixel per 30-day window, Schmitt et al. 2019), so the "
          "measured NaN-month count is 0 and `--cloud-interp` is a no-op here; "
          "the PCHIP/linear strategies matter for datasets with cloud gaps, "
          "not for this cloud-free dataset.",
          "- The `collapse` approach has no temporal axis, so `TemporalCNN1D` "
          "is not applicable (marked `-`).",
          "- Active-class macro-F1 weights only the classes present in each "
          "evaluation set; classes present vary per region (e.g. sugarcane is "
          "rare outside the tropics), so cross-region F1 comparisons are "
          "indicative, not exact.",
          "- Single seed (42), one split: results are exact for this "
          "configuration; the paper (Tseng et al. 2021) averages 10 seeds, so "
          "report deltas with that caveat."]
    out_md = os.path.join(ROOT, "reports", "FULL_DATASET_BENCHMARK.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(f"[report] written -> {out_md}")


_METHODOLOGY = """\
**Feature engineering approaches**

- **baseline (216 features).** The complete 18-band x 12-month stack as
  released with CropHarvest (Tseng et al., NeurIPS Datasets & Benchmarks
  2021): Sentinel-1 VV/VH, Sentinel-2 B2-B12, ERA5 temperature and
  precipitation, SRTM elevation and slope, and NDVI. This is the reference
  configuration used by the CropHarvest benchmark itself.
- **mdi9 / variance9 (108 features).** Channel pruning at band granularity so
  the CNN tensor stays [B, 9, 12]. Mean-decrease-impurity importances come
  from a 400-tree Random Forest (Breiman, 2001); MDI is known to favour
  high-cardinality features (Strobl et al., 2008), which is why the SEA
  subset was additionally cross-checked with SHAP (Lundberg & Lee, 2017;
  Spearman rho = 0.979, see docs/FEATURE_ENGINEERING_RESULTS.md). The
  variance variant ranks channels by the variance of their z-scored monthly
  values - a model-free redundancy screen (Kuhn & Johnson, 2013). Both are
  fitted on the train split only.
- **indices (264 features).** Spectral indices are the standard way to
  compress physically-meaningful vegetation/water signal into a single band
  and dominate crop-mapping practice: NDWI (McFeeters, 1996) highlights open
  water; LSWI (Xiao et al., 2005) is the canonical flooding indicator for
  rice mapping; NDRE (Barnes et al., 2000) uses the red-edge - sensitive to
  chlorophyll and canopy N status; EVI (Huete et al., 2002) improves on NDVI
  under aerosol and canopy-background variation. Formula references:
  Geopera docs (https://docs.geopera.com/spectral-indices/sensors/sentinel-2),
  USGS (https://www.usgs.gov/landsat-missions/landsat-surface-reflectance-derived-spectral-indices),
  Sentinel Hub IndexDB (https://custom-scripts.sentinel-hub.com/custom-scripts/sentinel-2/indexdb/).
- **sar (240 temporal + 8 static).** Rice responds strongly in cross-polarised
  SAR: flooded paddies produce a characteristic VH response (Kuenzer &
  Knauer, 2013 review; Nguyen et al., 2016 for Sentinel-1 rice mapping;
  Bouvet et al., 2009 for the VV/VH ratio). The VV-VH difference is the
  dB-domain VV/VH ratio, and the annual VV/VH statistics follow common
  radar time-series practice. Linear cloud-gap interpolation is paired with
  it (no-op on this cloud-free dataset).
- **collapse (72 features).** Replaces the time series with annual
  statistics per band - the classic 'static signature' baseline: if crops can
  be separated without temporal dynamics, static composites suffice (the
  design behind annual-composite products such as the USDA Cropland Data
  Layer, Boryan et al., 2011). Temporal information has repeatedly been shown
  decisive for crop-type discrimination (Foerster et al., 2012; Rußwurm &
  Koerner, 2020), so the gap between `collapse` and `baseline` quantifies the
  value of the 12-month phenology.

**Models**

- **Random Forest** (Breiman, 2001) and **Extra Trees** (Geurts et al., 2006):
  ensembles of unpruned trees; strong, almost tuning-free tabular baselines -
  Random Forest is the model CropHarvest's own benchmark reports.
- **XGBoost** (Chen & Guestrin, 2016) and **LightGBM** (Ke et al., 2017):
  histogram-based gradient boosting, the de-facto standard for tabular remote
  sensing benchmarks.
- **TemporalCNN1D** (`models.py`): 1D convolutions along the 12-month axis
  with the bands as input channels, following published crop time-series
  CNNs (e.g. Zhong et al., 2019; Pelletier et al., 2019).
- **SpectralTemporalCNN2D** (`models.py`, this benchmark): 2D convolutions
  over the spectral-temporal plane [B, 1, C, 12], so kernels see local
  neighbourhoods in BOTH band and time directions simultaneously - spectral
  neighbours (e.g. the red-edge sequence B5-B6-B7-B8A) that respond together
  inside a growth window become learnable local patterns, which the 1D
  variant can only capture indirectly through full-band channel mixing
  (2D/3D spectral-temporal convnets for crop classification: Zhong et al.,
  2019; Ji et al., 2018).

**References**

- Barnes, E.M. et al. (2000). Coincident detection of crop water stress,
  nitrogen status and canopy density using ground-based multispectral data.
- Boryan, C. et al. (2011). Monitoring US agriculture: the USDA NASS cropland
  data layer program. Geocarto International 26(5).
- Bouvet, A., Le Toan, T., Lam-Dao, N. (2009). Monitoring of the rice
  cropping system in the Mekong delta using ENVISAT/ASAR dual polarization
  data. IEEE TGRS 47(2).
- Breiman, L. (2001). Random forests. Machine Learning 45(1).
- Chen, T., Guestrin, C. (2016). XGBoost. KDD '16.
- Foerster, S. et al. (2012). Crop type mapping using spectral-temporal
  profiles and phenological information. Computers and Electronics in
  Agriculture 89.
- Fritsch, F.N., Carlson, R.E. (1980). Monotone piecewise cubic
  interpolation. SIAM J. Numerical Analysis 17(2).  [PCHIP]
- Geurts, P., Ernst, D., Wehenkel, L. (2006). Extremely randomized trees.
  Machine Learning 63(1).
- Huete, A. et al. (2002). Overview of the radiometric and biophysical
  performance of the MODIS vegetation indices. Remote Sensing of
  Environment 83(1-2).
- Ji, S., Zhang, C., Xu, A., Shi, Y., Duan, Y. (2018). 3D convolutional
  neural networks for crop classification with multi-temporal remote sensing
  images. Remote Sensing 10(1).
- Ke, G. et al. (2017). LightGBM. NeurIPS.
- Kuenzer, C., Knauer, K. (2013). Remote sensing of rice crop areas.
  International Journal of Remote Sensing 34(6).
- Kuhn, M., Johnson, K. (2013). Applied Predictive Modeling. Springer.
- Lundberg, S.M., Lee, S.-I. (2017). A unified approach to interpreting model
  predictions. NeurIPS.
- McFeeters, S.K. (1996). The use of the NDWI in the delineation of open
  water features. International Journal of Remote Sensing 17(7).
- Nguyen, D.B., Gruber, A., Wagner, W. (2016). Mapping rice extent and
  cropping scheme in the Mekong delta using Sentinel-1A data. Remote Sensing
  Letters 7(12).
- Pelletier, C., Webb, G.I., Petitjean, F. (2019). Temporal convolutional
  neural network for the classification of satellite image time series.
  Remote Sensing 11(5).
- Rußwurm, M., Koerner, M. (2020). Self-attention for raw optical satellite
  time series classification. ISPRS J. Photogrammetry and Remote Sensing 169.
- Schmitt, M. et al. (2019). Aggregating cloud-free Sentinel-2 images with
  Google Earth Engine. ISPRS Annals IV-2/W7.
- Strobl, C. et al. (2008). Conditional variable importance for random
  forests. BMC Bioinformatics 9(307).
- Tseng, G., Zvonkov, I., Nakalembe, C., Kerner, H. (2021). CropHarvest: a
  global dataset for crop-type classification. NeurIPS Datasets and
  Benchmarks Track.
- Xiao, X. et al. (2005). Mapping paddy rice agriculture in South and
  Southeast Asia using multi-temporal MODIS images. Remote Sensing of
  Environment 100(1-2).
- Zhong, L., Hu, L., Zhou, H. (2019). Deep learning based multi-temporal crop
  classification. Remote Sensing of Environment 221.
"""


if __name__ == "__main__":
    main()
