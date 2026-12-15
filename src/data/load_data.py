"""Dynamic CSV loader for raw NEPSE stock data."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from src.utils.config import CONFIG
from src.utils.logging import get_logger

logger = get_logger(__name__)

# Canonical column mapping (case-insensitive, whitespace-normalized)
CANONICAL_COLUMN_MAP = {
    "symbol": "symbol",
    "date": "date",
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "close",
    "percent change": "percent_change_raw",
    "percent_change": "percent_change_raw",
    "volume": "volume",
    "turnover": "turnover",
    "daily_return": "raw_daily_return",
    "log_return": "raw_log_return",
    "sma_5": "raw_sma_5",
    "sma_20": "raw_sma_20",
    "ema_12": "raw_ema_12",
    "ema_26": "raw_ema_26",
    "rsi_14": "raw_rsi_14",
    "macd": "raw_macd",
    "macd_signal": "raw_macd_signal",
    "atr_14": "raw_atr_14",
    "bb_middle": "raw_bb_middle",
    "bb_std": "raw_bb_std",
    "bb_upper": "raw_bb_upper",
    "bb_lower": "raw_bb_lower",
    "obv": "raw_obv",
}


def list_raw_csv_files(raw_dir: Optional[Path] = None) -> list[Path]:
    """Return sorted list of CSV files in data/raw/."""
    directory = raw_dir or CONFIG.data_raw_dir
    if not directory.exists():
        raise FileNotFoundError(
            f"Raw data directory not found: {directory}. "
            "Run `python -m src.data.download_data` to acquire the dataset."
        )
    files = sorted(directory.glob("*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No CSV files found in {directory}. "
            "Run `python -m src.data.download_data` to download the NEPSE dataset."
        )
    return files


def normalize_column_name(col: str) -> str:
    """Normalize a raw column name into a clean snake_case identifier."""
    cleaned = col.strip().lower()
    if cleaned in CANONICAL_COLUMN_MAP:
        return CANONICAL_COLUMN_MAP[cleaned]
    return cleaned.replace(" ", "_").replace("-", "_")


def load_raw_stock_file(file_path: Path) -> pd.DataFrame:
    """Load a single raw CSV file without mutating its original values."""
    if not file_path.exists():
        raise FileNotFoundError(f"Stock file not found: {file_path}")
    df = pd.read_csv(file_path)
    df["source_file"] = file_path.name
    df["file_ticker"] = file_path.stem
    return df


def load_combined_raw_data(
    raw_dir: Optional[Path] = None,
    standardize_columns: bool = True,
) -> pd.DataFrame:
    """Load and combine all raw CSV files while preserving original company identifiers.

    Precomputed technical indicator columns from the source dataset are prefixed
    with ``raw_`` when ``standardize_columns=True`` so they are never confused
    with strictly causal indicators computed by ``src/features/``.
    """
    files = list_raw_csv_files(raw_dir)
    frames: list[pd.DataFrame] = []

    for csv_path in files:
        try:
            df = load_raw_stock_file(csv_path)
            if standardize_columns:
                df = df.rename(columns={c: normalize_column_name(c) for c in df.columns})
            frames.append(df)
        except Exception as exc:
            logger.error("Failed to read %s: %s", csv_path, exc)
            raise

    combined = pd.concat(frames, ignore_index=True)
    logger.info("Loaded %d rows across %d CSV files.", len(combined), len(files))
    return combined


def load_processed_data(path: Optional[Path] = None) -> pd.DataFrame:
    """Load the cleaned, standardized NEPSE parquet dataset."""
    target = path or (CONFIG.data_processed_dir / "nepse_clean.parquet")
    if not target.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {target}. "
            "Run `python -m src.data.preprocess` or `python -m src.run_pipeline` first."
        )
    df = pd.read_parquet(target)
    df["date"] = pd.to_datetime(df["date"])
    return df
