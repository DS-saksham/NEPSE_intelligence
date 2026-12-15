"""Experiment A: Five-Session Return Direction Classification."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.features.feature_pipeline import MODEL_FEATURE_COLUMNS
from src.models.evaluation import (
    compute_classification_metrics,
    evaluate_classification_by_group,
)
from src.models.validation import (
    chronological_panel_split,
    generate_walk_forward_folds,
    split_summary_dict,
)
from src.utils.config import CONFIG
from src.utils.logging import get_logger

logger = get_logger(__name__)


def build_classification_models(random_seed: int = CONFIG.random_seed) -> dict[str, Pipeline]:
    """Construct all Experiment A candidate models with train-only preprocessing pipelines."""
    return {
        "Majority Baseline": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", DummyClassifier(strategy="most_frequent")),
            ]
        ),
        "Logistic Regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=0.5,
                        max_iter=1000,
                        random_state=random_seed,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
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
                    XGBClassifier(
                        n_estimators=200,
                        max_depth=4,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        min_child_weight=20,
                        eval_metric="logloss",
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
                    LGBMClassifier(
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


def _prepare_classification_frame(feat_df: pd.DataFrame) -> pd.DataFrame:
    """Filter rows with valid target_dir_5d and finite core features."""
    df = feat_df.dropna(subset=["target_dir_5d", "rolling_vol_60d", "rsi_14"]).copy()
    df["target_dir_5d"] = df["target_dir_5d"].astype(int)
    df["year"] = pd.to_datetime(df["date"]).dt.year.astype(str)
    # Replace +/-inf with NaN so train-only median imputer handles them safely
    for col in MODEL_FEATURE_COLUMNS:
        df[col] = df[col].replace([np.inf, -np.inf], np.nan)
    return df.reset_index(drop=True)


def run_classification_experiment(
    feat_df: pd.DataFrame,
    reports_dir: Optional[Path] = None,
    models_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Train, validate (chronological + walk-forward), and evaluate Experiment A models."""
    rep_dir = reports_dir or CONFIG.reports_dir
    mod_dir = (models_dir or CONFIG.models_dir) / "classification"
    rep_dir.mkdir(parents=True, exist_ok=True)
    mod_dir.mkdir(parents=True, exist_ok=True)

    df = _prepare_classification_frame(feat_df)
    split = chronological_panel_split(df)

    X = df[MODEL_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y = df["target_dir_5d"].to_numpy(dtype=int)

    X_train, y_train = X[split.train_idx], y[split.train_idx]
    X_val, y_val = X[split.val_idx], y[split.val_idx]
    X_test, y_test = X[split.test_idx], y[split.test_idx]

    models = build_classification_models()
    validation_results: dict[str, Any] = {}
    test_results: dict[str, Any] = {}
    fitted_models: dict[str, Pipeline] = {}
    test_predictions_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for name, pipe in models.items():
        logger.info("[Experiment A] Training %s on %d rows...", name, len(X_train))
        pipe.fit(X_train, y_train)
        fitted_models[name] = pipe

        # Validation evaluation (used for model selection)
        val_pred = pipe.predict(X_val)
        val_prob = pipe.predict_proba(X_val)[:, 1]
        validation_results[name] = compute_classification_metrics(y_val, val_pred, val_prob)

        # Untouched final test set evaluation
        test_pred = pipe.predict(X_test)
        test_prob = pipe.predict_proba(X_test)[:, 1]
        test_results[name] = compute_classification_metrics(y_test, test_pred, test_prob)
        test_predictions_map[name] = (test_pred, test_prob)

        safe_name = name.lower().replace(" ", "_")
        joblib.dump(pipe, mod_dir / f"{safe_name}.joblib")

    # Select best non-baseline model by validation ROC-AUC
    non_baseline = [m for m in validation_results if m != "Majority Baseline"]
    best_model_name = max(
        non_baseline,
        key=lambda m: validation_results[m].get("roc_auc") or 0.0,
    )
    best_pred, best_prob = test_predictions_map[best_model_name]

    # Per-company & per-year evaluation on test set for best model
    test_meta = df.iloc[split.test_idx][["symbol", "date", "year", "market_regime"]].copy()
    per_company = evaluate_classification_by_group(
        test_meta, y_test, best_pred, best_prob, group_col="symbol", min_samples=30
    )
    per_year = evaluate_classification_by_group(
        test_meta, y_test, best_pred, best_prob, group_col="year", min_samples=30
    )

    # Walk-forward validation across 5 chronological folds for Logistic Regression, LightGBM, and Baseline
    wf_folds = generate_walk_forward_folds(df, n_splits=CONFIG.walk_forward_splits)
    wf_model_names = ["Majority Baseline", "Logistic Regression", "LightGBM", "XGBoost"]
    walk_forward_results: list[dict[str, Any]] = []
    for fold in wf_folds:
        fold_entry: dict[str, Any] = {
            "fold_id": fold.fold_id,
            "train_period": f"{fold.train_start} to {fold.train_end}",
            "test_period": f"{fold.test_start} to {fold.test_end}",
            "train_rows": int(len(fold.train_idx)),
            "test_rows": int(len(fold.test_idx)),
            "models": {},
        }
        fresh_models = build_classification_models()
        for mname in wf_model_names:
            pipe = fresh_models[mname]
            pipe.fit(X[fold.train_idx], y[fold.train_idx])
            pred = pipe.predict(X[fold.test_idx])
            prob = pipe.predict_proba(X[fold.test_idx])[:, 1]
            m = compute_classification_metrics(y[fold.test_idx], pred, prob)
            fold_entry["models"][mname] = {
                "accuracy": m["accuracy"],
                "f1_score": m["f1_score"],
                "roc_auc": m["roc_auc"],
                "pr_auc": m["pr_auc"],
            }
        walk_forward_results.append(fold_entry)

    # Save sample of test predictions for dashboard plotting
    pred_sample = test_meta.copy().reset_index(drop=True)
    pred_sample["date"] = pd.to_datetime(pred_sample["date"]).dt.strftime("%Y-%m-%d")
    pred_sample["actual"] = y_test
    pred_sample["pred_class"] = best_pred
    pred_sample["pred_prob"] = np.round(best_prob, 4)
    pred_sample.to_parquet(CONFIG.data_processed_dir / "classification_test_preds.parquet", index=False)

    report = {
        "experiment": "Experiment A: Five-Session Return Direction Classification",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": CONFIG.random_seed,
        "target_definition": "Class 1 if (Close_{t+5} - Close_t)/Close_t > 0 else Class 0",
        "overlapping_target_note": (
            "Consecutive daily rows have overlapping 5-session target horizons. "
            "A 5-session embargo gap (target_end_date < next_split_start_date) is enforced "
            "between train, validation, and test splits to eliminate boundary target leakage."
        ),
        "feature_columns": MODEL_FEATURE_COLUMNS,
        "split_summary": split_summary_dict(split),
        "selected_best_model_by_val_auc": best_model_name,
        "validation_metrics": validation_results,
        "test_metrics": test_results,
        "walk_forward_validation": walk_forward_results,
        "best_model_per_company_test": sorted(
            per_company, key=lambda r: (r["roc_auc"] or 0.0), reverse=True
        ),
        "best_model_per_year_test": per_year,
    }

    out_path = rep_dir / "ml_classification_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info("[Experiment A] Complete. Best model by Val ROC-AUC: %s. Saved to %s", best_model_name, out_path)
    return report
