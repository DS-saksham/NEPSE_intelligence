"""Unit tests for data validation, OHLC checks, sorting, and cleaning."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.preprocess import clean_nepse_dataframe
from src.data.validate_data import check_ohlc_integrity


def _sample_raw_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "symbol": [" nabil ", "NABIL", "NABIL", "NABIL", "EBL", "EBL"],
            "date": [
                "2023-01-03",
                "2023-01-01",
                "2023-01-02",
                "2023-01-02",  # duplicate date
                "2023-01-01",
                "2023-01-02",
            ],
            "open": [105.0, 100.0, 102.0, 102.0, 0.0, 210.0],  # 0.0 open to repair
            "high": [108.0, 104.0, 106.0, 106.0, 205.0, 200.0],  # EBL day 2: high < open (OHLC violation)
            "low": [103.0, 99.0, 101.0, 101.0, 195.0, 195.0],
            "close": [106.0, 102.0, 105.0, 105.0, 200.0, 205.0],
            "volume": [1000.0, 500.0, 800.0, 800.0, 0.0, 1500.0],
            "turnover": [106000.0, 51000.0, 84000.0, 84000.0, 0.0, 307500.0],
            "raw_rsi_14": [50.0, 30.0, 45.0, 45.0, 20.0, 40.0],  # should be dropped
        }
    )


def test_check_ohlc_integrity_detects_violations() -> None:
    df = _sample_raw_df()
    report = check_ohlc_integrity(df)
    assert report["zero_or_negative_open"] == 1
    assert report["zero_volume"] == 1
    assert report["high_lt_open"] == 1
    assert report["any_ohlc_violation"] >= 1


def test_clean_nepse_dataframe_sorting_dedup_and_causal_repair() -> None:
    raw = _sample_raw_df()
    clean, log = clean_nepse_dataframe(raw)

    # Raw indicator column must be removed
    assert "raw_rsi_14" not in clean.columns

    # Duplicate (NABIL, 2023-01-02) removed -> 5 rows remain
    assert len(clean) == 5
    assert log["final_rows"] == 5

    # Tickers standardized
    assert set(clean["symbol"].unique()) == {"EBL", "NABIL"}

    # Strictly sorted chronologically within each symbol
    for _, grp in clean.groupby("symbol"):
        assert grp["date"].is_monotonic_increasing

    # Zero open causally repaired using same-row close
    ebl_day1 = clean[(clean["symbol"] == "EBL") & (clean["date"] == pd.Timestamp("2023-01-01"))].iloc[0]
    assert bool(ebl_day1["open_was_repaired"]) is True
    assert ebl_day1["open"] == pytest.approx(200.0)
    assert bool(ebl_day1["is_zero_volume"]) is True

    # OHLC violation flagged, not silently deleted
    ebl_day2 = clean[(clean["symbol"] == "EBL") & (clean["date"] == pd.Timestamp("2023-01-02"))].iloc[0]
    assert bool(ebl_day2["ohlc_violation"]) is True

    # Returns computed strictly within symbol (first row NaN)
    nabil = clean[clean["symbol"] == "NABIL"].reset_index(drop=True)
    assert np.isnan(nabil.loc[0, "daily_return"])
    assert nabil.loc[1, "daily_return"] == pytest.approx((105.0 / 102.0) - 1.0)
    assert nabil.loc[1, "log_return"] == pytest.approx(np.log(105.0 / 102.0))
