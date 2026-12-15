"""Reusable, strictly causal feature engineering pipeline and feature dictionary."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.analysis.market_regimes import assign_causal_market_regimes
from src.features.price_features import add_price_features
from src.features.technical_indicators import add_technical_indicators
from src.features.volume_features import add_volume_features
from src.utils.config import CONFIG
from src.utils.logging import get_logger

logger = get_logger(__name__)

MODEL_FEATURE_COLUMNS: list[str] = [
    # Price & return features
    "daily_return",
    "log_return",
    "hl_pct_range",
    "oc_pct_change",
    "ret_lag_1",
    "ret_lag_2",
    "ret_lag_3",
    "ret_lag_5",
    "ret_lag_10",
    "rolling_ret_5d",
    "rolling_ret_10d",
    "rolling_ret_20d",
    "rolling_vol_5d",
    "rolling_vol_20d",
    "rolling_vol_60d",
    "vol_ratio_5_20",
    # Technical indicators
    "rsi_14",
    "macd",
    "macd_signal",
    "macd_hist",
    "close_to_sma_20",
    "sma_5_to_20",
    "close_to_ema_12",
    "atr_14_pct",
    "bb_width",
    "bb_pos",
    "obv_pct_change_5d",
    # Volume features
    "log_volume",
    "volume_pct_change",
    "relative_volume_20d",
    "price_volume_interaction",
]

FEATURE_DICTIONARY: list[dict[str, str]] = [
    {
        "name": "daily_return",
        "category": "Price",
        "definition": "Daily simple return of closing price",
        "calculation": "(close_t / close_{t-1}) - 1",
        "dependencies": "close_t, close_{t-1}",
        "availability_timestamp": "close_t",
        "leakage_risk": "Low; strictly uses t and t-1 within the same symbol.",
    },
    {
        "name": "log_return",
        "category": "Price",
        "definition": "Daily continuously compounded (logarithmic) return",
        "calculation": "ln(close_t / close_{t-1})",
        "dependencies": "close_t, close_{t-1}",
        "availability_timestamp": "close_t",
        "leakage_risk": "Low; strictly causal.",
    },
    {
        "name": "hl_pct_range",
        "category": "Price",
        "definition": "Session high-low range relative to closing price",
        "calculation": "(high_t - low_t) / close_t",
        "dependencies": "high_t, low_t, close_t",
        "availability_timestamp": "close_t",
        "leakage_risk": "Low; uses session t OHLC only.",
    },
    {
        "name": "oc_pct_change",
        "category": "Price",
        "definition": "Intraday open-to-close percentage change",
        "calculation": "(close_t - open_t) / open_t",
        "dependencies": "open_t, close_t",
        "availability_timestamp": "close_t",
        "leakage_risk": "Low; uses session t OHLC only (note NEPSE open-price quirks).",
    },
    {
        "name": "ret_lag_{1,2,3,5,10}",
        "category": "Price",
        "definition": "Lagged daily simple returns from 1, 2, 3, 5, and 10 sessions ago",
        "calculation": "daily_return_{t-k}",
        "dependencies": "daily_return_{t-k}",
        "availability_timestamp": "close_{t-k}",
        "leakage_risk": "None; strictly lagged within symbol.",
    },
    {
        "name": "rolling_ret_{5,10,20}d",
        "category": "Rolling",
        "definition": "Trailing 5-, 10-, and 20-session cumulative price returns",
        "calculation": "(close_t / close_{t-w}) - 1",
        "dependencies": "close_t, close_{t-w}",
        "availability_timestamp": "close_t",
        "leakage_risk": "None; trailing window only.",
    },
    {
        "name": "rolling_vol_{5,20,60}d",
        "category": "Rolling",
        "definition": "Trailing 5-, 20-, and 60-session realized return standard deviation",
        "calculation": "std(daily_return_{t-w+1..t}, ddof=1)",
        "dependencies": "daily_return_{t-w+1..t}",
        "availability_timestamp": "close_t",
        "leakage_risk": "None; strictly backward-looking rolling window.",
    },
    {
        "name": "vol_ratio_5_20",
        "category": "Rolling",
        "definition": "Short-to-medium realized volatility ratio",
        "calculation": "rolling_vol_5d / rolling_vol_20d",
        "dependencies": "rolling_vol_5d, rolling_vol_20d",
        "availability_timestamp": "close_t",
        "leakage_risk": "None; ratio of two causal rolling volatilities.",
    },
    {
        "name": "rsi_14",
        "category": "Technical",
        "definition": "14-session Wilder's Relative Strength Index (recomputed causally)",
        "calculation": "100 - 100 / (1 + EWM_14(gain) / EWM_14(loss))",
        "dependencies": "close_{<=t}",
        "availability_timestamp": "close_t",
        "leakage_risk": "None; replaces leaked raw_rsi_14 from source CSVs.",
    },
    {
        "name": "macd / macd_signal / macd_hist",
        "category": "Technical",
        "definition": "MACD (12, 26), 9-session EMA signal, and histogram",
        "calculation": "EMA_12(close) - EMA_26(close); signal = EMA_9(MACD)",
        "dependencies": "close_{<=t}",
        "availability_timestamp": "close_t",
        "leakage_risk": "None; scale-dependent across stocks (tree models handle naturally; linear models scale on train fold).",
    },
    {
        "name": "close_to_sma_20 / sma_5_to_20 / close_to_ema_12",
        "category": "Technical",
        "definition": "Scale-free relative price deviations from SMA(20), SMA(5)/SMA(20), and EMA(12)",
        "calculation": "(price_or_fast / slow_ma) - 1",
        "dependencies": "close_{<=t}",
        "availability_timestamp": "close_t",
        "leakage_risk": "None; trailing averages only.",
    },
    {
        "name": "atr_14_pct",
        "category": "Technical",
        "definition": "14-session Average True Range normalized by closing price",
        "calculation": "EWM_14(TrueRange) / close_t",
        "dependencies": "high_{<=t}, low_{<=t}, close_{<=t}",
        "availability_timestamp": "close_t",
        "leakage_risk": "None; causal Wilder EWM.",
    },
    {
        "name": "bb_width / bb_pos",
        "category": "Technical",
        "definition": "Bollinger Band (20, 2sd) normalized width and relative position",
        "calculation": "(BB_Upper - BB_Lower) / SMA_20; (close - BB_Lower) / (BB_Upper - BB_Lower)",
        "dependencies": "close_{t-19..t}",
        "availability_timestamp": "close_t",
        "leakage_risk": "None; trailing 20-session window.",
    },
    {
        "name": "obv_pct_change_5d",
        "category": "Technical",
        "definition": "5-session percentage change in On-Balance Volume (clipped to [-10, 10])",
        "calculation": "(OBV_t - OBV_{t-5}) / |OBV_{t-5}|",
        "dependencies": "close_{<=t}, volume_{<=t}",
        "availability_timestamp": "close_t",
        "leakage_risk": "None; strictly cumulative up to t.",
    },
    {
        "name": "log_volume / volume_pct_change / relative_volume_20d / price_volume_interaction",
        "category": "Volume",
        "definition": "Log volume, 1-day volume change, volume vs 20-session average, and return x relative volume",
        "calculation": "ln(1+V_t); (V_t - V_{t-1})/V_{t-1}; V_t / mean(V_{t-19..t}); R_t * rel_vol_20d",
        "dependencies": "volume_{<=t}, daily_return_t",
        "availability_timestamp": "close_t",
        "leakage_risk": "None; uses only current and past volume.",
    },
]


def add_targets(df: pd.DataFrame, horizon: int = CONFIG.target_horizon) -> pd.DataFrame:
    """Generate forward-looking targets strictly aligned to prediction timestamp t.

    - ``target_fwd_return_5d``: (Close_{t+h} - Close_t) / Close_t
    - ``target_dir_5d``: 1 if target_fwd_return_5d > 0 else 0 (NaN where future close unavailable)
    - ``target_vol_5d``: sample std of next h daily returns (R_{t+1}, ..., R_{t+h})
    - ``target_end_date``: date of session t+h (used by validation.py to enforce embargo separation)
    """
    out = df.sort_values(["symbol", "date"], kind="mergesort").copy()

    fwd_close = out.groupby("symbol")["close"].shift(-horizon)
    out["target_end_date"] = out.groupby("symbol")["date"].shift(-horizon)
    out["target_fwd_return_5d"] = (fwd_close - out["close"]) / out["close"]
    out["target_dir_5d"] = np.where(
        out["target_fwd_return_5d"].notna(),
        (out["target_fwd_return_5d"] > 0).astype(float),
        np.nan,
    )

    # Realized volatility of next `horizon` daily returns: R_{t+1} .. R_{t+horizon}
    def _fwd_vol(s: pd.Series) -> pd.Series:
        # shift(-1) aligns R_{t+1} at index t; rolling(h) ending at t+h-1 shifted back by -(h-1)
        return s.shift(-1).rolling(window=horizon, min_periods=horizon).std(ddof=1).shift(-(horizon - 1))

    out["target_vol_5d"] = out.groupby("symbol")["daily_return"].transform(_fwd_vol)
    return out


def build_feature_dataset(
    clean_df: pd.DataFrame,
    save_output: bool = True,
    reports_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Execute the complete causal feature engineering pipeline and save feature dictionary."""
    df = add_price_features(clean_df)
    df = add_volume_features(df)
    df = add_technical_indicators(df)

    # Attach causal market regime at date t (for evaluation & regime-wise SHAP, not raw target leakage)
    regime_df = assign_causal_market_regimes(clean_df)[["date", "market_regime"]]
    df = df.merge(regime_df, on="date", how="left")

    df = add_targets(df, horizon=CONFIG.target_horizon)

    if save_output:
        CONFIG.ensure_directories()
        out_path = CONFIG.data_processed_dir / "features_panel.parquet"
        df.to_parquet(out_path, index=False)
        save_feature_dictionary(reports_dir or CONFIG.reports_dir)
        logger.info(
            "Feature pipeline complete: %d rows, %d model features saved to %s",
            len(df),
            len(MODEL_FEATURE_COLUMNS),
            out_path,
        )

    return df


def save_feature_dictionary(reports_dir: Path) -> None:
    """Save machine-readable JSON and human-readable Markdown feature dictionary."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / "feature_dictionary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_feature_columns": MODEL_FEATURE_COLUMNS,
                "feature_count": len(MODEL_FEATURE_COLUMNS),
                "definitions": FEATURE_DICTIONARY,
            },
            f,
            indent=2,
        )

    lines = [
        "# NEPSE Intelligence — Feature Dictionary",
        "",
        f"Total model features: **{len(MODEL_FEATURE_COLUMNS)}** (all strictly causal at `close_t`).",
        "",
        "| Feature | Category | Calculation | Availability | Leakage Risk |",
        "| --- | --- | --- | --- | --- |",
    ]
    for item in FEATURE_DICTIONARY:
        lines.append(
            f"| `{item['name']}` | {item['category']} | `{item['calculation']}` | "
            f"`{item['availability_timestamp']}` | {item['leakage_risk']} |"
        )
    (reports_dir / "feature_dictionary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
