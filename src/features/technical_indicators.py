"""Strictly causal technical indicators recomputed directly from OHLCV."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _compute_symbol_indicators(grp: pd.DataFrame) -> pd.DataFrame:
    """Compute causal technical indicators for a single chronologically sorted symbol."""
    close = grp["close"]
    high = grp["high"]
    low = grp["low"]
    volume = grp["volume"].clip(lower=0.0)

    res = pd.DataFrame(index=grp.index)

    # Simple Moving Averages & Ratios
    sma_5 = close.rolling(window=5, min_periods=5).mean()
    sma_20 = close.rolling(window=20, min_periods=20).mean()
    sma_50 = close.rolling(window=50, min_periods=50).mean()
    res["sma_5"] = sma_5
    res["sma_20"] = sma_20
    res["sma_50"] = sma_50
    res["close_to_sma_20"] = close / sma_20.replace(0, np.nan) - 1.0
    res["sma_5_to_20"] = sma_5 / sma_20.replace(0, np.nan) - 1.0

    # Exponential Moving Averages & MACD
    ema_12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema_26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    macd = ema_12 - ema_26
    macd_signal = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    res["ema_12"] = ema_12
    res["ema_26"] = ema_26
    res["close_to_ema_12"] = close / ema_12.replace(0, np.nan) - 1.0
    res["macd"] = macd
    res["macd_signal"] = macd_signal
    res["macd_hist"] = macd - macd_signal

    # Wilder's RSI (14) — strictly causal, NaN during warmup
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # Where avg_loss == 0 and avg_gain > 0 -> RSI = 100; both 0 -> RSI = 50
    rsi = np.where((avg_loss == 0) & (avg_gain > 0), 100.0, rsi)
    rsi = np.where((avg_loss == 0) & (avg_gain == 0), 50.0, rsi)
    res["rsi_14"] = pd.Series(rsi, index=grp.index)
    res.loc[avg_gain.isna(), "rsi_14"] = np.nan

    # True Range & ATR (14)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_14 = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    res["atr_14"] = atr_14
    res["atr_14_pct"] = atr_14 / close.replace(0, np.nan)

    # Bollinger Bands (20, 2 std)
    bb_std = close.rolling(window=20, min_periods=20).std(ddof=1)
    bb_upper = sma_20 + 2.0 * bb_std
    bb_lower = sma_20 - 2.0 * bb_std
    res["bb_upper"] = bb_upper
    res["bb_lower"] = bb_lower
    res["bb_width"] = (bb_upper - bb_lower) / sma_20.replace(0, np.nan)
    res["bb_pos"] = (close - bb_lower) / (bb_upper - bb_lower).replace(0, np.nan)

    # On-Balance Volume (OBV) and causal 5-day scaled slope
    direction = np.sign(delta.fillna(0.0))
    obv = (direction * volume).cumsum()
    res["obv"] = obv
    obv_lag5 = obv.shift(5)
    obv_denom = obv_lag5.abs().replace(0, np.nan)
    res["obv_pct_change_5d"] = ((obv - obv_lag5) / obv_denom).clip(lower=-10.0, upper=10.0)

    return res


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute all technical indicators strictly causally per company."""
    out = df.sort_values(["symbol", "date"], kind="mergesort").copy()
    ind_frames = [_compute_symbol_indicators(grp) for _, grp in out.groupby("symbol", sort=False)]
    indicators = pd.concat(ind_frames).reindex(out.index)
    return pd.concat([out, indicators], axis=1)
