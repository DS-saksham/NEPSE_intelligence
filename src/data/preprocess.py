"""Leakage-free cleaning and preprocessing pipeline for NEPSE stock data."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.data.load_data import load_combined_raw_data
from src.utils.config import CONFIG
from src.utils.logging import get_logger

logger = get_logger(__name__)

CORE_COLUMNS = ["symbol", "date", "open", "high", "low", "close", "volume", "turnover"]


def clean_nepse_dataframe(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean and standardize raw combined NEPSE data without introducing future leakage.

    Documented preprocessing rules:
    1. Standardize ticker symbols (strip whitespace, uppercase) and parse dates.
    2. Retain core OHLCV + turnover columns; drop precomputed raw technical indicators
       because audit revealed non-causal first-day values (e.g., RSI_14 populated on day 1).
    3. Sort strictly chronologically by (symbol, date).
    4. Deduplicate (symbol, date) deterministically by keeping the last record if exact/near duplicates exist.
    5. Drop only rows with invalid/missing date or non-positive/missing close price (cannot compute returns).
    6. Repair zero/missing open prices causally by flagging ``open_was_repaired`` and setting open=close
       when open <= 0 and close > 0 (never using future rows).
    7. Flag (do NOT silently delete) OHLC relationship violations, zero-volume sessions, and extreme returns
       (|R_t| > 15%, often corporate-action adjustments) so downstream analyses can inspect or filter transparently.
    """
    log: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "initial_rows": int(len(raw_df)),
        "steps": [],
    }

    df = raw_df.copy()

    # 1. Keep core columns that exist
    available_core = [c for c in CORE_COLUMNS if c in df.columns]
    df = df[available_core].copy()
    log["steps"].append({
        "step": "select_core_columns",
        "columns_kept": available_core,
        "reason": "Drop precomputed technical indicators to eliminate non-causal leakage; recompute causally in src/features/.",
        "rows_after": int(len(df)),
    })

    # 2. Standardize symbols & parse dates
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    invalid_dates = int(df["date"].isna().sum())
    if invalid_dates > 0:
        df = df.dropna(subset=["date"])
    log["steps"].append({
        "step": "parse_dates_and_symbols",
        "invalid_dates_dropped": invalid_dates,
        "rows_after": int(len(df)),
    })

    # 3. Coerce numeric OHLCV columns
    for col in ["open", "high", "low", "close", "volume", "turnover"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # 4. Sort chronologically within each company
    df = df.sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True)

    # 5. Deduplicate (symbol, date)
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["symbol", "date"], keep="last").reset_index(drop=True)
    dedup_removed = before_dedup - len(df)
    log["steps"].append({
        "step": "deduplicate_symbol_date",
        "duplicates_removed": int(dedup_removed),
        "rows_after": int(len(df)),
    })

    # 6. Drop invalid close prices (NaN or <= 0)
    before_close = len(df)
    df = df[df["close"].notna() & (df["close"] > 0)].copy()
    invalid_close_dropped = before_close - len(df)
    log["steps"].append({
        "step": "drop_invalid_close_prices",
        "rows_dropped": int(invalid_close_dropped),
        "rows_after": int(len(df)),
    })

    # 7. Causal repair of zero/missing Open (same-row only, zero future info)
    open_invalid = df["open"].isna() | (df["open"] <= 0)
    df["open_was_repaired"] = open_invalid
    df.loc[open_invalid, "open"] = df.loc[open_invalid, "close"]

    high_invalid = df["high"].isna() | (df["high"] <= 0)
    low_invalid = df["low"].isna() | (df["low"] <= 0)
    df.loc[high_invalid, "high"] = df.loc[high_invalid, ["open", "close"]].max(axis=1)
    df.loc[low_invalid, "low"] = df.loc[low_invalid, ["open", "close"]].min(axis=1)

    log["steps"].append({
        "step": "causal_same_row_ohl_repair",
        "open_repaired_count": int(open_invalid.sum()),
        "high_repaired_count": int(high_invalid.sum()),
        "low_repaired_count": int(low_invalid.sum()),
        "rows_after": int(len(df)),
    })

    # 8. Flag OHLC relationship violations (do not silently drop)
    df["ohlc_violation"] = (
        (df["high"] < df["low"])
        | (df["high"] < df["open"])
        | (df["high"] < df["close"])
        | (df["low"] > df["open"])
        | (df["low"] > df["close"])
    )
    # Provide clean envelope columns while preserving raw OHLC values
    df["volume"] = df["volume"].fillna(0.0).clip(lower=0.0)
    if "turnover" in df.columns:
        df["turnover"] = df["turnover"].fillna(0.0).clip(lower=0.0)
    df["is_zero_volume"] = df["volume"] == 0

    # 9. Compute strictly causal daily simple & log returns within each symbol
    df["daily_return"] = df.groupby("symbol")["close"].pct_change()
    df["log_return"] = np.log(df["close"] / df.groupby("symbol")["close"].shift(1))
    df["is_extreme_return"] = df["daily_return"].abs() > CONFIG.extreme_return_threshold

    log["steps"].append({
        "step": "flag_anomalies_and_compute_returns",
        "ohlc_violation_flagged": int(df["ohlc_violation"].sum()),
        "zero_volume_flagged": int(df["is_zero_volume"].sum()),
        "extreme_return_flagged": int(df["is_extreme_return"].sum()),
        "rows_after": int(len(df)),
    })

    log["final_rows"] = int(len(df))
    log["num_companies"] = int(df["symbol"].nunique())
    log["date_min"] = str(df["date"].min().date())
    log["date_max"] = str(df["date"].max().date())

    return df.reset_index(drop=True), log


def run_preprocessing(
    raw_dir: Optional[Path] = None,
    output_path: Optional[Path] = None,
    reports_dir: Optional[Path] = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run full preprocessing pipeline and persist cleaned parquet + preprocessing log."""
    CONFIG.ensure_directories()
    raw_df = load_combined_raw_data(raw_dir=raw_dir, standardize_columns=True)

    # Save interim combined snapshot
    interim_path = CONFIG.data_interim_dir / "nepse_combined_raw.parquet"
    raw_df.to_parquet(interim_path, index=False)

    clean_df, log = clean_nepse_dataframe(raw_df)

    out_file = output_path or (CONFIG.data_processed_dir / "nepse_clean.parquet")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_parquet(out_file, index=False)

    rep_dir = reports_dir or CONFIG.reports_dir
    rep_dir.mkdir(parents=True, exist_ok=True)
    log_path = rep_dir / "preprocessing_log.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)

    logger.info(
        "Preprocessing complete: %d rows, %d companies (%s to %s). Saved to %s",
        len(clean_df),
        clean_df["symbol"].nunique(),
        log["date_min"],
        log["date_max"],
        out_file,
    )
    return clean_df, log


if __name__ == "__main__":
    run_preprocessing()
