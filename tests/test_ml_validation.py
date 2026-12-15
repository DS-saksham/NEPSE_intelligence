"""Unit tests for target generation, chronological embargo splits, and evaluation metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.feature_pipeline import add_targets
from src.models.evaluation import compute_classification_metrics, compute_regression_metrics
from src.models.validation import chronological_panel_split, generate_walk_forward_folds


def _synthetic_panel(n_days: int = 120) -> pd.DataFrame:
    dates = pd.bdate_range("2021-01-04", periods=n_days)
    frames = []
    for sym, base in [("AAA", 100.0), ("BBB", 200.0)]:
        close = base + np.arange(n_days, dtype=float)
        df = pd.DataFrame({"symbol": sym, "date": dates, "close": close})
        df["daily_return"] = df["close"].pct_change()
        frames.append(df)
    panel = pd.concat(frames, ignore_index=True)
    return add_targets(panel, horizon=5).dropna(subset=["target_dir_5d", "target_vol_5d"]).reset_index(drop=True)


def test_target_generation_exact_values() -> None:
    panel = _synthetic_panel(40)
    aaa = panel[panel["symbol"] == "AAA"].reset_index(drop=True)
    # Close increases monotonically by +1/day -> 5-session forward return is strictly positive
    expected_ret = (aaa.loc[5, "close"] - aaa.loc[0, "close"]) / aaa.loc[0, "close"]
    assert aaa.loc[0, "target_fwd_return_5d"] == pytest.approx(expected_ret)
    assert aaa.loc[0, "target_dir_5d"] == 1.0
    # Future volatility is std of next 5 daily returns
    expected_vol = aaa["daily_return"].iloc[1:6].std(ddof=1)
    assert aaa.loc[0, "target_vol_5d"] == pytest.approx(expected_vol)


def test_chronological_split_has_zero_leakage_and_embargo() -> None:
    panel = _synthetic_panel(120)
    split = chronological_panel_split(panel, embargo_sessions=5)

    train_dates = pd.to_datetime(panel.iloc[split.train_idx]["date"])
    train_target_ends = pd.to_datetime(panel.iloc[split.train_idx]["target_end_date"])
    val_dates = pd.to_datetime(panel.iloc[split.val_idx]["date"])
    val_target_ends = pd.to_datetime(panel.iloc[split.val_idx]["target_end_date"])
    test_dates = pd.to_datetime(panel.iloc[split.test_idx]["date"])

    # Strict chronological ordering AND zero target-horizon overlap into next split
    assert train_dates.max() < val_dates.min()
    assert train_target_ends.max() < val_dates.min()
    assert val_dates.max() < test_dates.min()
    assert val_target_ends.max() < test_dates.min()


def test_walk_forward_folds_are_expanding_and_embargoed() -> None:
    panel = _synthetic_panel(120)
    folds = generate_walk_forward_folds(panel, n_splits=4, embargo_sessions=5)
    assert len(folds) == 4

    prev_train_len = 0
    for fold in folds:
        assert len(fold.train_idx) > prev_train_len
        prev_train_len = len(fold.train_idx)
        train_ends = pd.to_datetime(panel.iloc[fold.train_idx]["target_end_date"])
        test_starts = pd.to_datetime(panel.iloc[fold.test_idx]["date"])
        assert train_ends.max() < test_starts.min()


def test_evaluation_metrics_sanity() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    y_prob = np.array([0.1, 0.6, 0.8, 0.9])
    cm = compute_classification_metrics(y_true, y_pred, y_prob)
    assert cm["accuracy"] == pytest.approx(0.75)
    assert cm["roc_auc"] == pytest.approx(1.0)
    assert cm["confusion_matrix"] == [[1, 1], [0, 2]]

    rm = compute_regression_metrics(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))
    assert rm["mae"] == pytest.approx(0.0)
    assert rm["rmse"] == pytest.approx(0.0)
    assert rm["r2"] == pytest.approx(1.0)
