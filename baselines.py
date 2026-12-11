"""Shallow tabular baselines for the crop-classification benchmark."""
from __future__ import annotations

import sys

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from config import NUM_CLASSES, TARGET_CLASS


def _gbdt_model(seed: int):
    try:
        import lightgbm as lgb
        return lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=31,
            random_state=seed, verbosity=-1, n_jobs=-1), "LightGBM"
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.05, random_state=seed), "HistGradientBoosting"


def _xgb_model(seed: int):
    try:
        from xgboost import XGBClassifier
    except ImportError:
        sys.exit("[baseline] xgboost is required - run: pip install xgboost")
    return XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=6,
                         n_jobs=-1, random_state=seed,
                         tree_method="hist"), "XGBoost"


def _rf_model(seed: int):
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=400, n_jobs=-1,
                                  random_state=seed), "RandomForest"


def _et_model(seed: int):
    from sklearn.ensemble import ExtraTreesClassifier
    return ExtraTreesClassifier(n_estimators=400, n_jobs=-1,
                                random_state=seed), "ExtraTrees"


def run_tabular_baseline(train_df, test_df, config, feature_cols,
                         model_name: str = "lightgbm"):
    """Fit a shallow baseline on the same train/test split as the CNN."""
    if model_name == "lightgbm":
        model, name = _gbdt_model(config.seed)
    elif model_name == "xgboost":
        model, name = _xgb_model(config.seed)
    elif model_name == "rf":
        model, name = _rf_model(config.seed)
    elif model_name == "extratrees":
        model, name = _et_model(config.seed)
    else:
        raise ValueError(f"unknown baseline model '{model_name}'")

    X_train, X_test = train_df[feature_cols], test_df[feature_cols]
    if model_name in ("rf", "extratrees"):
        X_train = X_train.to_numpy(dtype=np.float32)
        X_test = X_test.to_numpy(dtype=np.float32)
        med = np.nanmedian(X_train, axis=0, keepdims=True)
        X_train = np.where(np.isnan(X_train), med, X_train)
        X_test = np.where(np.isnan(X_test), med, X_test)
    y_train = train_df[TARGET_CLASS].to_numpy()
    y_test = test_df[TARGET_CLASS].to_numpy()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    results = {
        "model": name,
        "test_accuracy_pct": round(float(accuracy_score(y_test, y_pred)) * 100, 2),
        "macro_f1_pct": round(float(f1_score(y_test, y_pred, average="macro",
                                             zero_division=0)) * 100, 2),
        "confusion_matrix": confusion_matrix(y_test, y_pred,
                                             labels=range(NUM_CLASSES)).tolist(),
        "y_true": y_test.tolist(),
        "y_pred": y_pred.tolist(),
    }
    print(f"[baseline] {name} (raw {len(feature_cols)} features, "
          f"{NUM_CLASSES} classes): test acc {results['test_accuracy_pct']}% "
          f"| macro-F1 {results['macro_f1_pct']}%")
    return results, model
