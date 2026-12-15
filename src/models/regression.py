"""Experiment B: Five-Session Realized Volatility Forecasting."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.features.feature_pipeline import MODEL_FEATURE_COLUMNS
from src.models.evaluation import (
    compute_regression_metrics,
    evaluate_regression_by_regime,
)
from src.models.validation import (
    chronological_panel_split,
    generate_walk_forward_folds,
    split_summary_dict,
)
from src.utils.config import CONFIG
from src.utils.logging import get_logger

logger = get_logger(__name__)


def build_regression_models(random_seed: int = CONFIG.random_seed) -> dict[str, Pipeline]:
    """Construct all Experiment B ML regressors with train-only preprocessing."""
    return {
        "Linear Regression (Ridge)": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=10.0)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=200,
                        max_depth=8,
                        min_samples_leaf=50,
                        random_state=random_seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "XGBoost": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    XGBRegressor(
                        n_estimators=200,
                        max_depth=4,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        min_child_weight=20,
                        random_state=random_seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "LightGBM": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    LGBMRegressor(
                        n_estimators=200,
                        max_depth=5,
                        num_leaves=31,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        min_child_samples=50,
                        random_state=random_seed,
                        n_jobs=-1,
                        verbose=-1,
                    ),
                ),
            ]
        ),
    }


def _prepare_regression_frame(feat_df: pd.DataFrame) -> pd.DataFrame:
    """Filter rows with valid target_vol_5d and finite core features."""
    df = feat_df.dropna(subset=["target_vol_5d", "rolling_vol_20d", "rolling_vol_60d", "rsi_14"]).copy()
    for col in MODEL_FEATURE_COLUMNS:
        df[col] = df[col].replace([np.inf, -np.inf], np.nan)
    return df.reset_index(drop=True)


def run_volatility_experiment(
    feat_df: pd.DataFrame,
    reports_dir: Optional[Path] = None,
    models_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Train, validate (chronological + walk-forward), and evaluate Experiment B models."""
    rep_dir = reports_dir or CONFIG.reports_dir
    mod_dir = (models_dir or CONFIG.models_dir) / "regression"
    rep_dir.mkdir(parents=True, exist_ok=True)
    mod_dir.mkdir(parents=True, exist_ok=True)

    df = _prepare_regression_frame(feat_df)
    split = chronological_panel_split(df)

    X = df[MODEL_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y = df["target_vol_5d"].to_numpy(dtype=np.float64)
    hist_vol_20 = df["rolling_vol_20d"].to_numpy(dtype=np.float64)

    X_train, y_train = X[split.train_idx], y[split.train_idx]
    X_val, y_val = X[split.val_idx], y[split.val_idx]
    X_test, y_test = X[split.test_idx], y[split.test_idx]

    validation_results: dict[str, Any] = {}
    test_results: dict[str, Any] = {}
    test_preds_map: dict[str, np.ndarray] = {}

    # 1. Historical Volatility Baseline (trailing 20-session realized volatility)
    val_base = hist_vol_20[split.val_idx]
    test_base = hist_vol_20[split.test_idx]
    validation_results["Historical Volatility Baseline (20d)"] = compute_regression_metrics(y_val, val_base)
    test_results["Historical Volatility Baseline (20d)"] = compute_regression_metrics(y_test, test_base)
    test_preds_map["Historical Volatility Baseline (20d)"] = test_base

    # 2. ML Regressors
    models = build_regression_models()
    for name, pipe in models.items():
        logger.info("[Experiment B] Training %s on %d rows...", name, len(X_train))
        pipe.fit(X_train, y_train)

        val_pred = np.clip(pipe.predict(X_val), 0.0, None)
        test_pred = np.clip(pipe.predict(X_test), 0.0, None)

        validation_results[name] = compute_regression_metrics(y_val, val_pred)
        test_results[name] = compute_regression_metrics(y_test, test_pred)
        test_preds_map[name] = test_pred

        safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        joblib.dump(pipe, mod_dir / f"{safe_name}.joblib")

    # Select best ML model by validation RMSE
    ml_names = list(models.keys())
    best_model_name = min(ml_names, key=lambda m: validation_results[m]["rmse"])
    best_test_pred = test_preds_map[best_model_name]

    # Regime breakdown on test set (by causal market regime + by trailing volatility tertile)
    test_meta = df.iloc[split.test_idx][["symbol", "date", "market_regime", "rolling_vol_20d"]].copy()
    per_market_regime = evaluate_regression_by_regime(y_test, best_test_pred, test_meta["market_regime"])

    # Volatility regime tertiles defined strictly from training set quantiles (no test leakage!)
    q33, q67 = np.nanquantile(hist_vol_20[split.train_idx], [0.333, 0.667])
    vol_regime_test = pd.Series(
        np.where(
            test_meta["rolling_vol_20d"].values <= q33,
            "Low Volatility",
            np.where(test_meta["rolling_vol_20d"].values <= q67, "Medium Volatility", "High Volatility"),
        )
    )
    per_vol_regime = evaluate_regression_by_regime(y_test, best_test_pred, vol_regime_test)

    # Walk-forward validation across 5 folds
    wf_folds = generate_walk_forward_folds(df, n_splits=CONFIG.walk_forward_splits)
    wf_model_names = ["Linear Regression (Ridge)", "LightGBM", "XGBoost"]
    walk_forward_results: list[dict[str, Any]] = []
    for fold in wf_folds:
        fold_entry: dict[str, Any] = {
            "fold_id": fold.fold_id,
            "train_period": f"{fold.train_start} to {fold.train_end}",
            "test_period": f"{fold.test_start} to {fold.test_end}",
            "train_rows": int(len(fold.train_idx)),
            "test_rows": int(len(fold.test_idx)),
            "models": {
                "Historical Volatility Baseline (20d)": compute_regression_metrics(
                    y[fold.test_idx], hist_vol_20[fold.test_idx]
                )
            },
        }
        fresh_models = build_regression_models()
        for mname in wf_model_names:
            pipe = fresh_models[mname]
            pipe.fit(X[fold.train_idx], y[fold.train_idx])
            pred = np.clip(pipe.predict(X[fold.test_idx]), 0.0, None)
            fold_entry["models"][mname] = compute_regression_metrics(y[fold.test_idx], pred)
        walk_forward_results.append(fold_entry)

    # Save test predictions for dashboard plotting
    pred_out = test_meta.copy().reset_index(drop=True)
    pred_out["date"] = pd.to_datetime(pred_out["date"]).dt.strftime("%Y-%m-%d")
    pred_out["actual_vol_5d"] = y_test
    pred_out["baseline_vol_20d"] = test_base
    pred_out["pred_vol_5d"] = best_test_pred
    pred_out.to_parquet(CONFIG.data_processed_dir / "volatility_test_preds.parquet", index=False)

    report = {
        "experiment": "Experiment B: Five-Session Realized Volatility Forecasting",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": CONFIG.random_seed,
        "target_definition": "Sample standard deviation of next 5 daily returns: std(R_{t+1}..R_{t+5})",
        "feature_columns": MODEL_FEATURE_COLUMNS,
        "split_summary": split_summary_dict(split),
        "selected_best_model_by_val_rmse": best_model_name,
        "validation_metrics": validation_results,
        "test_metrics": test_results,
        "walk_forward_validation": walk_forward_results,
        "best_model_by_market_regime_test": per_market_regime,
        "best_model_by_volatility_regime_test": per_vol_regime,
    }

    out_path = rep_dir / "ml_volatility_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info("[Experiment B] Complete. Best model by Val RMSE: %s. Saved to %s", best_model_name, out_path)
    return report
