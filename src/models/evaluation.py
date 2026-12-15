"""Evaluation metrics for classification and volatility forecasting experiments."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, Any]:
    """Compute comprehensive classification metrics including calibration."""
    y_true_int = np.asarray(y_true, dtype=int)
    y_pred_int = np.asarray(y_pred, dtype=int)
    y_prob_f = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)

    has_both_classes = len(np.unique(y_true_int)) == 2
    roc_auc = float(roc_auc_score(y_true_int, y_prob_f)) if has_both_classes else float("nan")
    pr_auc = float(average_precision_score(y_true_int, y_prob_f)) if has_both_classes else float("nan")
    brier = float(brier_score_loss(y_true_int, y_prob_f))

    cm = confusion_matrix(y_true_int, y_pred_int, labels=[0, 1]).tolist()

    # Calibration curve (10 quantile bins)
    try:
        prob_true, prob_pred = calibration_curve(y_true_int, y_prob_f, n_bins=10, strategy="quantile")
        cal_curve = {
            "mean_predicted_prob": [round(float(x), 4) for x in prob_pred],
            "fraction_of_positives": [round(float(x), 4) for x in prob_true],
        }
    except Exception:
        cal_curve = {"mean_predicted_prob": [], "fraction_of_positives": []}

    return {
        "n_samples": int(len(y_true_int)),
        "positive_rate": round(float(y_true_int.mean()), 4),
        "accuracy": round(float(accuracy_score(y_true_int, y_pred_int)), 4),
        "precision": round(float(precision_score(y_true_int, y_pred_int, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_int, y_pred_int, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true_int, y_pred_int, zero_division=0)), 4),
        "roc_auc": round(roc_auc, 4) if not np.isnan(roc_auc) else None,
        "pr_auc": round(pr_auc, 4) if not np.isnan(pr_auc) else None,
        "brier_score": round(brier, 4),
        "confusion_matrix": cm,
        "calibration_curve": cal_curve,
    }


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Compute MAE, RMSE, and R-squared for volatility forecasting."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    return {
        "n_samples": int(len(yt)),
        "mae": round(float(mean_absolute_error(yt, yp)), 6),
        "rmse": round(float(root_mean_squared_error(yt, yp)), 6),
        "r2": round(float(r2_score(yt, yp)), 4),
        "mean_actual": round(float(np.mean(yt)), 6),
        "mean_predicted": round(float(np.mean(yp)), 6),
    }


def evaluate_classification_by_group(
    meta_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    group_col: str,
    min_samples: int = 20,
) -> list[dict[str, Any]]:
    """Break down classification metrics by company or time period."""
    eval_df = meta_df[[group_col]].copy().reset_index(drop=True)
    eval_df["y_true"] = np.asarray(y_true, dtype=int)
    eval_df["y_pred"] = np.asarray(y_pred, dtype=int)
    eval_df["y_prob"] = np.asarray(y_prob, dtype=float)

    rows = []
    for grp_val, grp in eval_df.groupby(group_col):
        if len(grp) < min_samples:
            continue
        m = compute_classification_metrics(grp["y_true"].values, grp["y_pred"].values, grp["y_prob"].values)
        rows.append(
            {
                group_col: str(grp_val),
                "n_samples": m["n_samples"],
                "positive_rate": m["positive_rate"],
                "accuracy": m["accuracy"],
                "f1_score": m["f1_score"],
                "roc_auc": m["roc_auc"],
            }
        )
    return rows


def evaluate_regression_by_regime(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    regimes: pd.Series,
) -> list[dict[str, Any]]:
    """Evaluate volatility forecasting performance across volatility/market regimes."""
    eval_df = pd.DataFrame(
        {"regime": regimes.astype(str).values, "y_true": y_true, "y_pred": y_pred}
    )
    rows = []
    for reg, grp in eval_df.groupby("regime"):
        if len(grp) < 20:
            continue
        m = compute_regression_metrics(grp["y_true"].values, grp["y_pred"].values)
        rows.append({"regime": reg, **m})
    return rows
