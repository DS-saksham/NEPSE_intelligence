"""Strictly causal price and rolling return/volatility features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.config import CONFIG


def add_price_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal price, lagged return, momentum, and rolling volatility features."""
    out = df.sort_values(["symbol", "date"], kind="mergesort").copy()

    if "daily_return" not in out.columns:
        out["daily_return"] = out.groupby("symbol")["close"].pct_change()
    if "log_return" not in out.columns:
        out["log_return"] = np.log(out["close"] / out.groupby("symbol")["close"].shift(1))

    # Intraday / session range features (available at close_t)
    out["hl_pct_range"] = (out["high"] - out["low"]) / out["close"].replace(0, np.nan)
    out["oc_pct_change"] = (out["close"] - out["open"]) / out["open"].replace(0, np.nan)

    # Lagged daily returns
    for lag in CONFIG.lag_returns:
        out[f"ret_lag_{lag}"] = out.groupby("symbol")["daily_return"].shift(lag)

    # Rolling cumulative returns (price momentum)
    for w in CONFIG.return_windows:
        out[f"rolling_ret_{w}d"] = out.groupby("symbol")["close"].pct_change(w)

    # Rolling realized volatility (standard deviation of daily returns)
    for w in CONFIG.volatility_windows:
        out[f"rolling_vol_{w}d"] = out.groupby("symbol")["daily_return"].transform(
            lambda s: s.rolling(window=w, min_periods=w).std(ddof=1)
        )

    # Volatility ratio (short-term vs medium-term regime shift indicator)
    out["vol_ratio_5_20"] = out["rolling_vol_5d"] / out["rolling_vol_20d"].replace(0, np.nan)
    return out
