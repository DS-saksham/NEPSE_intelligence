"""Unit tests for return calculation, rolling features, and strict causal alignment."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.feature_pipeline import MODEL_FEATURE_COLUMNS, build_feature_dataset


def _synthetic_stock_df(n: int = 80, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n)
    rets = rng.normal(0.001, 0.02, size=n)
    close = 500.0 * np.cumprod(1.0 + rets)
    open_p = close * (1.0 + rng.normal(0.0, 0.005, size=n))
    high = np.maximum(open_p, close) * (1.0 + rng.uniform(0.0, 0.015, size=n))
    low = np.minimum(open_p, close) * (1.0 - rng.uniform(0.0, 0.015, size=n))
    vol = rng.integers(1000, 50000, size=n).astype(float)

    df = pd.DataFrame(
        {
            "symbol": "TEST",
            "date": dates,
            "open": open_p,
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
            "turnover": close * vol,
        }
    )
    df["daily_return"] = df["close"].pct_change()
    df["log_return"] = np.log(df["close"] / df["close"].shift(1))
    return df


def test_rolling_features_and_rsi_warmup() -> None:
    df = _synthetic_stock_df(80)
    feat = build_feature_dataset(df, save_output=False)

    # First 13 rows of RSI_14 must be NaN (proving no backward fill / future leakage)
    assert feat["rsi_14"].iloc[:13].isna().all()
    assert feat["rsi_14"].iloc[20:].notna().all()

    # Check 5-session rolling volatility matches manual std of trailing 5 daily returns
    idx = 30
    expected_vol5 = feat["daily_return"].iloc[idx - 4 : idx + 1].std(ddof=1)
    assert feat["rolling_vol_5d"].iloc[idx] == pytest.approx(expected_vol5)

    # All declared model features must exist
    for col in MODEL_FEATURE_COLUMNS:
        assert col in feat.columns


def test_strict_causal_feature_timestamp_alignment() -> None:
    """Perturbing future prices/volumes after index t must NOT change any feature at index <= t."""
    df_orig = _synthetic_stock_df(80)
    df_perturbed = df_orig.copy()

    cutoff_idx = 65
    # Drastically alter all prices & volumes strictly AFTER cutoff_idx
    df_perturbed.loc[cutoff_idx + 1 :, "close"] *= 3.5
    df_perturbed.loc[cutoff_idx + 1 :, "high"] *= 3.5
    df_perturbed.loc[cutoff_idx + 1 :, "low"] *= 3.5
    df_perturbed.loc[cutoff_idx + 1 :, "open"] *= 3.5
    df_perturbed.loc[cutoff_idx + 1 :, "volume"] *= 10.0
    df_perturbed["daily_return"] = df_perturbed["close"].pct_change()
    df_perturbed["log_return"] = np.log(df_perturbed["close"] / df_perturbed["close"].shift(1))

    feat_orig = build_feature_dataset(df_orig, save_output=False)
    feat_pert = build_feature_dataset(df_perturbed, save_output=False)

    for col in MODEL_FEATURE_COLUMNS:
        s1 = feat_orig.loc[:cutoff_idx, col]
        s2 = feat_pert.loc[:cutoff_idx, col]
        pd.testing.assert_series_equal(s1, s2, check_exact=False, rtol=1e-12, atol=1e-12)
