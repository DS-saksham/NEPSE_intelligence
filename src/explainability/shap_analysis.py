"""SHAP explainability for Experiment A (classification) and Experiment B (volatility)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
import shap

from src.features.feature_pipeline import MODEL_FEATURE_COLUMNS
from src.models.validation import chronological_panel_split
from src.utils.config import CONFIG
from src.utils.logging import get_logger

logger = get_logger(__name__)


def _extract_shap_2d(shap_values: Any) -> np.ndarray:
    """Normalize SHAP output across tree/linear binary or regression explainers to 2D (n, p)."""
    if isinstance(shap_values, list):
        arr = np.asarray(shap_values[-1], dtype=np.float64)
    else:
        arr = np.asarray(shap_values, dtype=np.float64)
    if arr.ndim == 3:
        # (n_samples, n_features, 2) -> positive class index 1
        arr = arr[:, :, 1]
    return arr


def _extract_expected_value(exp_val: Any) -> float:
    if isinstance(exp_val, (list, np.ndarray)):
        arr = np.asarray(exp_val, dtype=float).ravel()
        return float(arr[-1])
    return float(exp_val)


def _compute_model_shap(
    pipe: Any,
    X_bg: np.ndarray,
    X_sample: np.ndarray,
    is_linear: bool = False,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Transform features using the trained pipeline preprocessor and compute SHAP values."""
    # Apply all steps except the final estimator
    X_bg_t = X_bg.copy()
    X_sample_t = X_sample.copy()
    for _, step in pipe.steps[:-1]:
        X_bg_t = step.transform(X_bg_t)
        X_sample_t = step.transform(X_sample_t)

    model = pipe.steps[-1][1]
    if is_linear:
        explainer = shap.LinearExplainer(model, X_bg_t)
        sv = explainer.shap_values(X_sample_t)
    else:
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_sample_t)

    sv_2d = _extract_shap_2d(sv)
    base_val = _extract_expected_value(explainer.expected_value)
    return sv_2d, base_val, X_sample_t


def _summarize_experiment_shap(
    task_name: str,
    model_files: dict[str, tuple[Path, bool]],
    df_clean: pd.DataFrame,
    sample_size: int = 1200,
    shap_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Compute global, cross-model, dependence, individual, and regime-wise SHAP summaries."""
    split = chronological_panel_split(df_clean)
    rng = np.random.default_rng(CONFIG.random_seed)

    bg_idx = rng.choice(split.train_idx, size=min(400, len(split.train_idx)), replace=False)
    eval_idx = rng.choice(split.test_idx, size=min(sample_size, len(split.test_idx)), replace=False)

    X_all = df_clean[MODEL_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    X_bg = X_all[bg_idx]
    X_eval = X_all[eval_idx]
    eval_meta = df_clean.iloc[eval_idx][["symbol", "date", "market_regime"]].reset_index(drop=True)

    global_importance_by_model: dict[str, list[dict[str, Any]]] = {}
    primary_model_name: Optional[str] = None
    primary_sv: Optional[np.ndarray] = None
    primary_base: float = 0.0

    for mname, (mpath, is_linear) in model_files.items():
        if not mpath.exists():
            continue
        logger.info("[SHAP - %s] Explaining %s...", task_name, mname)
        pipe = joblib.load(mpath)
        sv_2d, base_val, _ = _compute_model_shap(pipe, X_bg, X_eval, is_linear=is_linear)
        mean_abs = np.mean(np.abs(sv_2d), axis=0)
        order = np.argsort(mean_abs)[::-1]
        global_importance_by_model[mname] = [
            {
                "feature": MODEL_FEATURE_COLUMNS[i],
                "mean_abs_shap": round(float(mean_abs[i]), 6),
                "mean_shap": round(float(np.mean(sv_2d[:, i])), 6),
            }
            for i in order
        ]
        # Prefer LightGBM or XGBoost as primary model for detailed plots
        if primary_model_name is None or mname in ("LightGBM", "XGBoost"):
            primary_model_name = mname
            primary_sv = sv_2d
            primary_base = base_val

    assert primary_sv is not None and primary_model_name is not None

    # Save compact parquet of SHAP values + raw feature values for interactive Plotly dependence & beeswarm
    if shap_dir is not None:
        shap_dir.mkdir(parents=True, exist_ok=True)
        out_df = pd.DataFrame(X_eval, columns=MODEL_FEATURE_COLUMNS)
        for i, col in enumerate(MODEL_FEATURE_COLUMNS):
            out_df[f"shap_{col}"] = primary_sv[:, i]
        out_df["symbol"] = eval_meta["symbol"].values
        out_df["date"] = pd.to_datetime(eval_meta["date"]).dt.strftime("%Y-%m-%d").values
        out_df["market_regime"] = eval_meta["market_regime"].astype(str).values
        out_df.to_parquet(shap_dir / f"{task_name}_shap_sample.parquet", index=False)

    # Individual prediction waterfall examples (highest positive, lowest negative, median)
    total_shap = primary_sv.sum(axis=1)
    example_indices = {
        "highest_predicted_shift": int(np.argmax(total_shap)),
        "lowest_predicted_shift": int(np.argmin(total_shap)),
        "median_predicted_shift": int(np.argsort(total_shap)[len(total_shap) // 2]),
    }
    individual_examples = []
    for label, idx in example_indices.items():
        contribs = [
            {
                "feature": MODEL_FEATURE_COLUMNS[j],
                "feature_value": None if np.isnan(X_eval[idx, j]) else round(float(X_eval[idx, j]), 6),
                "shap_value": round(float(primary_sv[idx, j]), 6),
            }
            for j in np.argsort(np.abs(primary_sv[idx]))[::-1][:10]
        ]
        individual_examples.append(
            {
                "case": label,
                "symbol": str(eval_meta.loc[idx, "symbol"]),
                "date": str(pd.Timestamp(eval_meta.loc[idx, "date"]).date()),
                "market_regime": str(eval_meta.loc[idx, "market_regime"]),
                "base_value": round(primary_base, 6),
                "prediction_margin": round(float(primary_base + total_shap[idx]), 6),
                "top_10_contributions": contribs,
            }
        )

    # Regime-wise SHAP importance (top 5 features per market regime)
    regime_importance: dict[str, list[dict[str, Any]]] = {}
    for reg, grp in eval_meta.groupby("market_regime"):
        if len(grp) < 25:
            continue
        idxs = grp.index.to_numpy()
        reg_mean = np.mean(np.abs(primary_sv[idxs]), axis=0)
        top5 = np.argsort(reg_mean)[::-1][:5]
        regime_importance[str(reg)] = [
            {"feature": MODEL_FEATURE_COLUMNS[i], "mean_abs_shap": round(float(reg_mean[i]), 6)}
            for i in top5
        ]

    # Volume vs Volatility feature group share of total mean |SHAP|
    mean_abs_primary = np.mean(np.abs(primary_sv), axis=0)
    total_imp = float(np.sum(mean_abs_primary)) or 1.0
    vol_feats = {"rolling_vol_5d", "rolling_vol_20d", "rolling_vol_60d", "vol_ratio_5_20", "atr_14_pct", "bb_width", "hl_pct_range"}
    volume_feats = {"log_volume", "volume_pct_change", "relative_volume_20d", "price_volume_interaction", "obv_pct_change_5d"}
    vol_share = sum(float(mean_abs_primary[i]) for i, f in enumerate(MODEL_FEATURE_COLUMNS) if f in vol_feats) / total_imp
    volume_share = sum(float(mean_abs_primary[i]) for i, f in enumerate(MODEL_FEATURE_COLUMNS) if f in volume_feats) / total_imp

    return {
        "primary_explained_model": primary_model_name,
        "sample_size_explained": int(len(eval_idx)),
        "base_value": round(primary_base, 6),
        "global_importance_by_model": global_importance_by_model,
        "feature_group_share": {
            "volatility_features_pct": round(vol_share * 100.0, 2),
            "volume_features_pct": round(volume_share * 100.0, 2),
        },
        "individual_prediction_examples": individual_examples,
        "regime_wise_top_features": regime_importance,
    }


def run_shap_explainability(
    feat_df: pd.DataFrame,
    models_dir: Optional[Path] = None,
    reports_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Run SHAP explainability for both Experiment A and Experiment B."""
    m_dir = models_dir or CONFIG.models_dir
    r_dir = reports_dir or CONFIG.reports_dir
    s_dir = r_dir / "shap"
    s_dir.mkdir(parents=True, exist_ok=True)

    # Clean frames identical to ML training
    df_cls = feat_df.dropna(subset=["target_dir_5d", "rolling_vol_60d", "rsi_14"]).copy()
    df_reg = feat_df.dropna(subset=["target_vol_5d", "rolling_vol_20d", "rolling_vol_60d", "rsi_14"]).copy()
    for col in MODEL_FEATURE_COLUMNS:
        df_cls[col] = df_cls[col].replace([np.inf, -np.inf], np.nan)
        df_reg[col] = df_reg[col].replace([np.inf, -np.inf], np.nan)

    cls_models = {
        "Logistic Regression": (m_dir / "classification" / "logistic_regression.joblib", True),
        "XGBoost": (m_dir / "classification" / "xgboost.joblib", False),
        "LightGBM": (m_dir / "classification" / "lightgbm.joblib", False),
    }
    reg_models = {
        "Linear Regression (Ridge)": (m_dir / "regression" / "linear_regression_ridge.joblib", True),
        "XGBoost": (m_dir / "regression" / "xgboost.joblib", False),
        "LightGBM": (m_dir / "regression" / "lightgbm.joblib", False),
    }

    cls_shap = _summarize_experiment_shap("classification", cls_models, df_cls.reset_index(drop=True), shap_dir=s_dir)
    reg_shap = _summarize_experiment_shap("volatility", reg_models, df_reg.reset_index(drop=True), shap_dir=s_dir)

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "causal_vs_predictive_disclaimer": (
            "SHAP values quantify how much each feature contributed to a model's prediction relative "
            "to the baseline expectation. They measure statistical predictive contribution within the "
            "fitted model — NOT causal influence on why a stock price or volatility moved in the real market. "
            "Correlated technical indicators (e.g., SMA ratios, EMA ratios, RSI, MACD) also split attribution "
            "across redundant signals."
        ),
        "classification_shap": cls_shap,
        "volatility_shap": reg_shap,
    }

    out_path = r_dir / "shap_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    logger.info("SHAP explainability complete. Saved to %s", out_path)
    return result
