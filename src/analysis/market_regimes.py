"""Causal, point-in-time market regime identification for NEPSE."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.analysis.returns import compute_equal_weighted_proxy


def assign_causal_market_regimes(
    df: pd.DataFrame,
    trend_window: int = 60,
    vol_window: int = 60,
    min_history: int = 120,
) -> pd.DataFrame:
    """Assign point-in-time market regimes using strictly past/current proxy data.

    Regime definition (zero future information):
    - Trailing 60-session cumulative equal-weighted proxy return >= 0 -> 'Bull', else 'Bear'.
    - Trailing 60-session proxy volatility >= expanding historical median volatility -> 'High-Vol', else 'Low-Vol'.
    Combines into 4 regimes: Bull / Low-Vol, Bull / High-Vol, Bear / Low-Vol, Bear / High-Vol.
    """
    proxy = compute_equal_weighted_proxy(df).sort_values("date").reset_index(drop=True)
    r = proxy["ew_proxy_return"]

    proxy["trailing_60d_return"] = (1.0 + r).rolling(trend_window, min_periods=trend_window).apply(
        lambda x: float(np.prod(x) - 1.0), raw=True
    )
    proxy["trailing_60d_vol"] = r.rolling(vol_window, min_periods=vol_window).std(ddof=1)
    proxy["expanding_median_vol"] = proxy["trailing_60d_vol"].expanding(min_periods=min_history).median()

    def _label(row: pd.Series) -> str:
        if pd.isna(row["trailing_60d_return"]) or pd.isna(row["expanding_median_vol"]):
            return "Warmup"
        trend = "Bull" if row["trailing_60d_return"] >= 0 else "Bear"
        vol = "High-Vol" if row["trailing_60d_vol"] >= row["expanding_median_vol"] else "Low-Vol"
        return f"{trend} / {vol}"

    proxy["market_regime"] = proxy.apply(_label, axis=1)
    return proxy


def summarize_regimes(regime_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Summarize return and volatility characteristics across causal market regimes."""
    valid = regime_df[regime_df["market_regime"] != "Warmup"].copy()
    rows = []
    for regime, grp in valid.groupby("market_regime"):
        r = grp["ew_proxy_return"]
        rows.append(
            {
                "regime": regime,
                "sessions": int(len(grp)),
                "pct_of_classified_sessions": round(100.0 * len(grp) / max(len(valid), 1), 2),
                "mean_daily_return": float(r.mean()),
                "median_daily_return": float(r.median()),
                "daily_volatility": float(r.std(ddof=1)),
                "positive_day_pct": round(float((r > 0).mean() * 100.0), 2),
                "mean_total_volume": float(grp["total_volume"].mean()),
            }
        )
    return sorted(rows, key=lambda x: x["sessions"], reverse=True)
