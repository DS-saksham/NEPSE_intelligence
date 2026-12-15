"""Strictly causal trading volume and price-volume interaction features."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute causal volume dynamics and price-volume interaction features."""
    out = df.sort_values(["symbol", "date"], kind="mergesort").copy()
    vol = out["volume"].clip(lower=0.0)
    out["log_volume"] = np.log1p(vol)

    prev_vol = out.groupby("symbol")["volume"].shift(1).replace(0, np.nan)
    out["volume_pct_change"] = ((vol - prev_vol) / prev_vol).clip(lower=-5.0, upper=20.0)

    for w in (5, 20, 60):
        out[f"rolling_vol_avg_{w}d"] = out.groupby("symbol")["volume"].transform(
            lambda s: s.rolling(window=w, min_periods=w).mean()
        )

    out["relative_volume_20d"] = (
        vol / out["rolling_vol_avg_20d"].replace(0, np.nan)
    ).clip(upper=25.0)
    out["price_volume_interaction"] = out["daily_return"] * out["relative_volume_20d"]
    return out
