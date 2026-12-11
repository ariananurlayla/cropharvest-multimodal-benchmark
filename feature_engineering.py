"""
Feature engineering for the multimodal crop pipeline (advisor focus area).

Three capabilities, all fitted on the TRAIN split only (no leakage into
val/test):

  * Modality grouping + filtering  - S2 optical / S1 SAR / climate / terrain /
                                      spectral indices, per dataset schema.
                                      Powers the ablation experiments via
                                      ``--modalities``.
  * Channel selection & reduction  - variance threshold, Random-Forest MDI
                                      importance, SHAP (optional). Selection is
                                      done at CHANNEL granularity (a whole band
                                      with its 12 months) so the CNN's
                                      [B, C, 12] tensor stays valid.
  * Cloud-gap imputation           - tropical months are frequently cloudy.
                                      Strategies: 'median' (default),
                                      'linear', 'linear_median', 'pchip'.

The benchmark uses the 18 CropHarvest channels. Static features (if any) are
always kept; modality filtering and channel selection prune temporal
channels only.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from config import MONTHS

N_MONTHS = len(MONTHS)

# channel-prefix groups per dataset schema; used by --modalities.
# Static features are NOT listed: they are kept regardless of modality.
MODALITY_GROUPS: Dict[str, List[str]] = {
    "s1": ["VV", "VH"],
    "s2": ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9",
           "B11", "B12"],
    "climate": ["temperature_2m", "total_precipitation"],
    "terrain": ["elevation", "slope"],
    "index": ["NDVI"],
}


def filter_channels(channels: Sequence[str], modalities: Optional[str]) -> List[str]:
    """Keep only the channels belonging to the requested modality groups.

    ``modalities`` is a comma-separated list of group names (e.g. 's2,s1')
    or None (keep everything). Order follows the original channel list.
    """
    if not modalities:
        return list(channels)
    groups = MODALITY_GROUPS
    keep: List[str] = []
    for name in (m.strip().casefold() for m in modalities.split(",")):
        if name not in groups:
            raise ValueError(f"[feature_engineering] unknown modality '{name}' - "
                             f"choose from {sorted(groups)}")
        keep.extend(groups[name])
    keep_set = set(keep)
    filtered = [c for c in channels if c in keep_set]
    if not filtered:
        raise ValueError("[feature_engineering] the requested modalities match no "
                         "temporal channels in this schema")
    return filtered


# ---------------------------------------------------------------------------
# cloud-gap imputation ([N, C, 12] temporal tensors)
# ---------------------------------------------------------------------------

def _pchip(s: np.ndarray, months: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Shape-preserving cubic interpolation over the valid months."""
    try:
        from scipy.interpolate import PchipInterpolator
    except ImportError:
        raise ImportError("[feature_engineering] --cloud-interp pchip needs scipy - "
                          "run: pip install scipy") from None
    idx, val = months[valid], s[valid]
    if len(idx) < 2:
        return np.full_like(s, np.nan)
    return PchipInterpolator(idx, val, extrapolate=False)(months)


def cloud_interp(x_t: np.ndarray, strategy: str) -> np.ndarray:
    """Impute NaN (cloud/missing) months in a [N, C, 12] tensor.

    Strategies (config.cloud_interp / --cloud-interp):
      'median'         per channel-month median - the pre-FE behaviour, kept as
                       default so existing runs reproduce bit-identically
      'linear'         linear interpolation across the 12 months; months before
                       the first / after the last valid one take the nearest
                       valid value; an all-NaN series falls back to the median
      'linear_median'  linear for interior gaps only; edge gaps and all-NaN
                       series fall back to the per channel-month median
      'pchip'          shape-preserving cubic (PCHIP) for interior gaps with
                       linear edge handling (needs scipy)
    """
    if strategy == "median":
        med = np.nanmedian(x_t, axis=0, keepdims=True)
        return np.where(np.isnan(x_t), med, x_t)

    col_med = np.nanmedian(x_t, axis=0, keepdims=True)
    out = x_t.copy()
    months = np.arange(out.shape[2])
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            s = out[i, j]
            valid = ~np.isnan(s)
            if valid.all():
                continue
            if not valid.any():                     # whole series missing
                out[i, j] = col_med[0, j]
                continue
            idx, val = months[valid], s[valid]
            if strategy == "pchip":
                interp = _pchip(s, months, valid)
            else:
                interp = np.interp(months, idx, val)   # clamps at the edges
            if strategy == "linear":
                out[i, j] = np.where(valid, s, interp)
            else:  # 'pchip' or 'linear_median': median fallback outside range
                interior = (months > idx.min()) & (months < idx.max())
                fill = np.where(interior, interp, col_med[0, j])
                out[i, j] = np.where(valid, s, fill)
    return out


def impute_table(df: pd.DataFrame, temporal_cols: List[str], static_cols: List[str],
                 strategy: str) -> pd.DataFrame:
    """Copy of the feature table with imputed feature columns, for the tabular
    baselines. Applies the same cloud strategy as the CNN path so the tree
    models and the CNN see identical inputs; static columns get the median
    fill. Non-feature columns (targets, meta) pass through untouched.
    """
    x_t = df[temporal_cols].to_numpy(dtype=np.float32)
    x_t = cloud_interp(x_t.reshape(len(df), -1, N_MONTHS), strategy)
    x_s = df[static_cols].to_numpy(dtype=np.float32)
    med = np.nanmedian(x_s, axis=0, keepdims=True)
    x_s = np.where(np.isnan(x_s), med, x_s)
    x = np.concatenate([x_t.reshape(len(df), -1), x_s], axis=1)
    out = df.copy()
    out.loc[:, temporal_cols + static_cols] = x
    return out


# ---------------------------------------------------------------------------
# channel selection (fitted on train only)
# ---------------------------------------------------------------------------

def _train_matrix(train_df: pd.DataFrame, temporal_cols: List[str],
                  static_cols: List[str]) -> np.ndarray:
    """NaN-free float32 matrix of the train feature columns (median-filled)."""
    x = train_df[temporal_cols + static_cols].to_numpy(dtype=np.float32)
    med = np.nanmedian(x, axis=0, keepdims=True)
    return np.where(np.isnan(x), med, x)


def variance_scores(x: np.ndarray, channels: List[str]) -> Dict[str, float]:
    """Per-channel variance of the standardised channel-months.

    Each channel-month column is z-scored over the train samples first so the
    score compares across physically different units (reflectance, dB, K, mm).
    A channel whose 12 months barely vary across samples (near-constant, e.g.
    a flat terrain band) gets a score close to 0.
    """
    z = (x - x.mean(axis=0, keepdims=True)) / (x.std(axis=0, keepdims=True) + 1e-6)
    return {ch: float(z[:, i * N_MONTHS:(i + 1) * N_MONTHS].var())
            for i, ch in enumerate(channels)}


def fit_importance_model(x: np.ndarray, y: np.ndarray, seed: int):
    """Random Forest (400 trees) used only to derive MDI/SHAP channel scores."""
    from sklearn.ensemble import RandomForestClassifier
    model = RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=seed)
    model.fit(x, y)
    return model


def channel_importance_scores(model, temporal_cols: List[str],
                              channels: List[str]) -> Dict[str, float]:
    """Mean-decrease-impurity of each channel = sum of its 12 monthly columns."""
    imp = model.feature_importances_
    n_months = len(temporal_cols) // len(channels)
    return {ch: float(imp[i * n_months:(i + 1) * n_months].sum())
            for i, ch in enumerate(channels)}


def shap_scores(model, x: np.ndarray, temporal_cols: List[str],
                channels: List[str], seed: int) -> Dict[str, float]:
    """Mean |SHAP| per channel over a random train subsample (<=200 rows).

    SHAP is an optional dependency: pip install shap.
    """
    try:
        import shap
    except ImportError:
        raise ImportError("[feature_engineering] --select-features shap needs the "
                          "shap package - run: pip install shap") from None
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(x), size=min(len(x), 200), replace=False)
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(x[idx])
    if isinstance(values, list):                     # multiclass: list of [n, p]
        vals = np.mean([np.abs(v) for v in values], axis=0)
    else:
        vals = np.abs(values)
        if vals.ndim == 3:                           # newer API: [n, p, k]
            vals = vals.mean(axis=2)
    n_months = len(temporal_cols) // len(channels)
    return {ch: float(vals[:, i * n_months:(i + 1) * n_months].mean())
            for i, ch in enumerate(channels)}


def parse_select_spec(spec: str):
    """'variance:0.05' -> ('variance', '0.05'); 'importance:9' -> ('importance', '9')."""
    method, sep, arg = spec.partition(":")
    if not sep or not arg:
        raise ValueError(f"[feature_engineering] bad --select-features spec '{spec}' - "
                         "expected METHOD:ARG (variance:<t> | importance:<k> | shap:<k>)")
    return method.casefold(), arg


def select_channels(train_df: pd.DataFrame, y: np.ndarray, temporal_cols: List[str],
                    static_cols: List[str], channels: List[str], spec: str,
                    seed: int):
    """Prune temporal channels on the train split only.

    Returns ``(kept_channels, report)``; static columns are never pruned
    (they are reported only). The report is saved as
    ``reports/feature_selection.json`` by main.py.
    """
    method, arg = parse_select_spec(spec)
    x = _train_matrix(train_df, temporal_cols, static_cols)

    if method == "variance":
        threshold = float(arg)
        scores = variance_scores(x, channels)
        keep = [c for c in channels if scores[c] >= threshold]
        criteria = f"standardised variance >= {threshold}"
    elif method == "importance":
        k = int(arg)
        model = fit_importance_model(x, y, seed)
        scores = channel_importance_scores(model, temporal_cols, channels)
        keep = sorted(scores, key=scores.get, reverse=True)[:k]
        criteria = f"top-{k} channels by Random Forest MDI"
    elif method == "shap":
        k = int(arg)
        model = fit_importance_model(x, y, seed)
        scores = shap_scores(model, x, temporal_cols, channels, seed)
        keep = sorted(scores, key=scores.get, reverse=True)[:k]
        criteria = f"top-{k} channels by mean |SHAP|"
    else:
        raise ValueError(f"[feature_engineering] unknown selection method '{method}' - "
                         "choose variance, importance, or shap")

    dropped = [c for c in channels if c not in keep]
    print(f"[feature_engineering] channel selection ({criteria}): "
          f"{len(channels)} -> {len(keep)} channels")
    for ch in channels:
        flag = "keep" if ch in keep else "drop"
        print(f"    {flag:4s} {ch:20s} {scores[ch]:.5f}")

    report = {
        "method": method, "criteria": criteria,
        "n_channels_before": len(channels), "n_channels_after": len(keep),
        "kept": keep, "dropped": dropped,
        "scores": {ch: round(scores[ch], 6) for ch in channels},
    }
    return keep, report


# ---------------------------------------------------------------------------
# benchmark feature-engineering transforms (full-dataset benchmark)
# ---------------------------------------------------------------------------

def _band_prefix(channels: Sequence[str]) -> str:
    """Return the (empty) CropHarvest band prefix."""
    return ""


def add_spectral_indices(df: pd.DataFrame, channels: List[str]):
    """Append monthly NDWI, LSWI, NDRE and EVI computed from Sentinel-2 bands.

    Formulas (surface-reflectance conventions; the CropHarvest S2 stack is
    Level-1C TOA, see the benchmark report caveat):

      * NDWI  (McFeeters 1996)  (B3 - B8)  / (B3 + B8)     open water
      * LSWI  (Xiao et al. 2005)(B8A - B11)/(B8A + B11)    flooding / land
                                                            surface water (rice)
      * NDRE  (Barnes et al. 2000)(B8A - B5)/(B8A + B5)    red-edge NDVI
      * EVI   (Huete et al. 2002) 2.5 (B8 - B4) /
                            (B8 + 6 B4 - 7.5 B2 + 1)       canopy (low aerosol
                                                            sensitivity)

    The stored Sentinel-2 values are L1C digital numbers, so the bands are
    first divided by the standard Sentinel-2 quantification value 10000 (the
    ratio indices are scale-invariant; EVI's +1 offset is not). A tiny
    denominator floor keeps every index finite.

    Returns ``(df, channels)`` with the index channel-month columns appended;
    an index is skipped (with a warning) when a required band is missing or
    the channel name already exists.
    """
    p = _band_prefix(channels)
    DN_SCALE = 10000.0      # Sentinel-2 L1C quantification value

    def col(band, m):
        return f"{p}{band}_{m}"

    def has(*bands):
        return all(col(b, MONTHS[0]) in df.columns for b in bands)

    def safe_div(n, d):
        d = np.where(np.abs(d) < 1e-6, np.copysign(1e-6, d), d)
        return n / d

    out = df.copy()

    def ratio(name, num, den):
        if name in channels:
            print(f"[feature_engineering] skipping {name}: channel already present")
            return
        if not has(num, den):
            print(f"[feature_engineering] skipping {name}: required S2 band missing")
            return
        for m in MONTHS:
            n = out[col(num, m)].to_numpy(dtype=np.float64) / DN_SCALE
            d = out[col(den, m)].to_numpy(dtype=np.float64) / DN_SCALE
            out[f"{name}_{m}"] = safe_div(n - d, n + d)
        channels.append(name)
        print(f"[feature_engineering] added index channel {name} "
              f"({num}-{den})/{num}+{den})")

    ratio("NDWI", "B3", "B8")
    ratio("LSWI", "B8A", "B11")
    ratio("NDRE", "B8A", "B5")
    if "EVI" not in channels and has("B2", "B4", "B8"):
        for m in MONTHS:
            b2 = out[col("B2", m)].to_numpy(dtype=np.float64) / DN_SCALE
            b4 = out[col("B4", m)].to_numpy(dtype=np.float64) / DN_SCALE
            b8 = out[col("B8", m)].to_numpy(dtype=np.float64) / DN_SCALE
            out[f"EVI_{m}"] = safe_div(2.5 * (b8 - b4),
                                       b8 + 6.0 * b4 - 7.5 * b2 + 1.0)
        channels.append("EVI")
        print("[feature_engineering] added index channel EVI (Huete et al. 2002)")
    elif "EVI" in channels:
        print("[feature_engineering] skipping EVI: channel already present")
    return out, channels


def add_sar_features(df: pd.DataFrame, channels: List[str]):
    """Radar feature engineering: monthly VV-VH ratio/difference plus eight
    annual VV/VH statistics (mean/std/min/max). Returns ``(df, channels)``.
    """
    p = "S1_" if "S1_VV" in channels else ""
    vv, vh = f"{p}VV", f"{p}VH"
    out = df.copy()
    for m in MONTHS:
        out[f"VV_over_VH_{m}"] = out[f"{vv}_{m}"] - out[f"{vh}_{m}"]
        out[f"VH_minus_VV_{m}"] = out[f"{vh}_{m}"] - out[f"{vv}_{m}"]
    for name, base in (("VV", vv), ("VH", vh)):
        a = out[[f"{base}_{m}" for m in MONTHS]].to_numpy(dtype=np.float32)
        out[f"{name}_annual_mean"] = a.mean(axis=1)
        out[f"{name}_annual_std"] = a.std(axis=1)
        out[f"{name}_annual_min"] = a.min(axis=1)
        out[f"{name}_annual_max"] = a.max(axis=1)
    print("[feature_engineering] added SAR channels VV_over_VH, VH_minus_VV "
          "+ 8 annual radar statistics (static)")
    return out, channels + ["VV_over_VH", "VH_minus_VV"]


def temporal_collapse(df: pd.DataFrame, channels: List[str],
                      stats: Sequence[str] = ("mean", "std", "min", "max")):
    """'No time info' baseline: each channel's 12-month series collapses to
    its annual summary statistics, so the table becomes purely static. The
    monthly columns are dropped. Returns ``(df, [])`` - the CNN cannot
    consume a collapsed table (no temporal axis)."""
    out = df.copy()
    for ch in list(channels):
        cols = [f"{ch}_{m}" for m in MONTHS if f"{ch}_{m}" in df.columns]
        if not cols:
            continue
        a = df[cols].to_numpy(dtype=np.float32)
        for s in stats:
            out[f"{ch}_{s}"] = getattr(np, f"nan{s}")(a, axis=1)
        out = out.drop(columns=cols)
    print(f"[feature_engineering] temporal collapse: {len(channels)} channels "
          f"-> {len(channels) * len(stats)} static summary features")
    return out, []
