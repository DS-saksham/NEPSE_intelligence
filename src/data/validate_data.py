"""Comprehensive data audit and quality validation for raw NEPSE stock data."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.data.load_data import list_raw_csv_files, load_combined_raw_data
from src.utils.config import CONFIG
from src.utils.logging import get_logger

logger = get_logger(__name__)

RAW_TECHNICAL_COLUMNS = [
    "raw_daily_return",
    "raw_log_return",
    "raw_sma_5",
    "raw_sma_20",
    "raw_ema_12",
    "raw_ema_26",
    "raw_rsi_14",
    "raw_macd",
    "raw_macd_signal",
    "raw_atr_14",
    "raw_bb_middle",
    "raw_bb_std",
    "raw_bb_upper",
    "raw_bb_lower",
    "raw_obv",
]


def check_ohlc_integrity(df: pd.DataFrame) -> dict[str, int]:
    """Validate OHLC price relationships and non-positive price/volume anomalies."""
    o = pd.to_numeric(df["open"], errors="coerce")
    h = pd.to_numeric(df["high"], errors="coerce")
    l = pd.to_numeric(df["low"], errors="coerce")
    c = pd.to_numeric(df["close"], errors="coerce")
    v = pd.to_numeric(df["volume"], errors="coerce")

    valid_ohlc = o.notna() & h.notna() & l.notna() & c.notna()
    high_lt_low = int(((h < l) & valid_ohlc).sum())
    high_lt_open = int(((h < o) & valid_ohlc).sum())
    high_lt_close = int(((h < c) & valid_ohlc).sum())
    low_gt_open = int(((l > o) & valid_ohlc).sum())
    low_gt_close = int(((l > c) & valid_ohlc).sum())
    any_ohlc_violation = int(
        (valid_ohlc & ((h < l) | (h < o) | (h < c) | (l > o) | (l > c))).sum()
    )

    return {
        "zero_or_negative_open": int((o <= 0).sum()),
        "zero_or_negative_high": int((h <= 0).sum()),
        "zero_or_negative_low": int((l <= 0).sum()),
        "zero_or_negative_close": int((c <= 0).sum()),
        "negative_volume": int((v < 0).sum()),
        "zero_volume": int((v == 0).sum()),
        "high_lt_low": high_lt_low,
        "high_lt_open": high_lt_open,
        "high_lt_close": high_lt_close,
        "low_gt_open": low_gt_open,
        "low_gt_close": low_gt_close,
        "any_ohlc_violation": any_ohlc_violation,
    }


def run_data_audit(
    raw_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Inspect raw NEPSE CSV files and produce structured JSON & Markdown audit reports."""
    files = list_raw_csv_files(raw_dir)
    df = load_combined_raw_data(raw_dir=raw_dir, standardize_columns=True)

    out_dir = output_dir or CONFIG.reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Parse dates safely without mutating original strings until inspected
    parsed_dates = pd.to_datetime(df["date"], errors="coerce")
    invalid_dates = int(parsed_dates.isna().sum())
    df = df.copy()
    df["parsed_date"] = parsed_dates

    # Ticker consistency
    raw_symbols = df["symbol"].astype(str)
    stripped_upper = raw_symbols.str.strip().str.upper()
    inconsistent_tickers = int((raw_symbols != stripped_upper).sum())
    file_vs_symbol_mismatch = int((stripped_upper != df["file_ticker"].str.strip().str.upper()).sum())

    # Duplicates
    exact_duplicates = int(df.drop(columns=["source_file", "file_ticker", "parsed_date"]).duplicated().sum())
    duplicate_symbol_dates = int(
        df.assign(_sym=stripped_upper).duplicated(subset=["_sym", "parsed_date"]).sum()
    )

    # Missing values & dtypes
    missing_report = {
        col: {
            "missing_count": int(df[col].isna().sum()),
            "missing_pct": round(float(df[col].isna().mean() * 100.0), 4),
        }
        for col in df.columns
        if col not in {"source_file", "file_ticker", "parsed_date"}
    }
    dtype_report = {
        col: str(dtype)
        for col, dtype in df.dtypes.items()
        if col not in {"source_file", "file_ticker", "parsed_date"}
    }

    # OHLC integrity
    ohlc_report = check_ohlc_integrity(df)

    # Check precomputed technical indicators & potential leakage (e.g. non-NaN RSI_14 on first session)
    present_tech_cols = [c for c in RAW_TECHNICAL_COLUMNS if c in df.columns]
    df_sorted = df.assign(_sym=stripped_upper).sort_values(["_sym", "parsed_date"])
    first_rows = df_sorted.groupby("_sym", sort=False).head(1)
    first_day_rsi_non_null = (
        int(first_rows["raw_rsi_14"].notna().sum()) if "raw_rsi_14" in first_rows.columns else 0
    )

    # Extreme daily returns (computed strictly on sorted positive closes)
    close_num = pd.to_numeric(df_sorted["close"], errors="coerce")
    df_sorted["_close_num"] = close_num
    df_sorted["_calc_ret"] = df_sorted.groupby("_sym")["_close_num"].pct_change()
    valid_rets = df_sorted["_calc_ret"].replace([np.inf, -np.inf], np.nan).dropna()
    extreme_mask = valid_rets.abs() > CONFIG.extreme_return_threshold
    extreme_count = int(extreme_mask.sum())
    extreme_negative_gt_15 = int((valid_rets < -CONFIG.extreme_return_threshold).sum())
    extreme_positive_gt_15 = int((valid_rets > CONFIG.extreme_return_threshold).sum())

    # Top extreme return samples for investigation (corporate actions / splits / bonus adjustments)
    extreme_df = df_sorted.loc[valid_rets[extreme_mask].index, ["_sym", "date", "close", "_calc_ret"]].copy()
    extreme_df["abs_ret"] = extreme_df["_calc_ret"].abs()
    top_extremes = [
        {
            "symbol": row["_sym"],
            "date": str(row["date"]),
            "close": float(row["close"]) if pd.notna(row["close"]) else None,
            "daily_return": round(float(row["_calc_ret"]), 6),
        }
        for _, row in extreme_df.sort_values("abs_ret", ascending=False).head(10).iterrows()
    ]

    # Company coverage
    company_cov = (
        df_sorted.groupby("_sym")
        .agg(
            observations=("parsed_date", "count"),
            first_date=("parsed_date", "min"),
            last_date=("parsed_date", "max"),
            zero_volume_days=("volume", lambda s: int((pd.to_numeric(s, errors="coerce") == 0).sum())),
        )
        .reset_index()
    )
    company_cov["span_years"] = (
        (company_cov["last_date"] - company_cov["first_date"]).dt.days / 365.25
    ).round(2)

    # Empirical trading sessions per year
    unique_dates = df_sorted["parsed_date"].dropna().drop_duplicates().sort_values()
    sessions_per_year = unique_dates.dt.year.value_counts().sort_index().to_dict()
    full_years = [cnt for yr, cnt in sessions_per_year.items() if yr not in (unique_dates.dt.year.min(), unique_dates.dt.year.max())]
    median_sessions_per_year = int(np.median(full_years)) if full_years else CONFIG.default_annualization_days

    # Data quality warnings
    warnings: list[str] = []
    if ohlc_report["any_ohlc_violation"] > 0:
        warnings.append(
            f"Detected {ohlc_report['any_ohlc_violation']:,} OHLC relationship violations "
            f"(e.g., high < open: {ohlc_report['high_lt_open']:,}, low > open: {ohlc_report['low_gt_open']:,})."
        )
    if ohlc_report["zero_or_negative_open"] > 0 or ohlc_report["zero_or_negative_close"] > 0:
        warnings.append(
            f"Detected non-positive prices (open<=0: {ohlc_report['zero_or_negative_open']:,}, "
            f"close<=0: {ohlc_report['zero_or_negative_close']:,})."
        )
    if duplicate_symbol_dates > 0:
        warnings.append(f"Detected {duplicate_symbol_dates:,} duplicate (symbol, date) records.")
    if first_day_rsi_non_null > 0:
        warnings.append(
            f"Precomputed raw_rsi_14 is non-null on the VERY FIRST trading day for {first_day_rsi_non_null} "
            "companies, indicating backward-fill or non-causal calculation. Raw indicator columns MUST NOT be "
            "trusted for ML; all technical indicators will be recomputed strictly causally from OHLCV."
        )
    if extreme_count > 0:
        warnings.append(
            f"Detected {extreme_count:,} daily returns exceeding +/-{int(CONFIG.extreme_return_threshold * 100)}% "
            f"(positive: {extreme_positive_gt_15:,}, negative: {extreme_negative_gt_15:,}). "
            "Because NEPSE has a +/-10% daily circuit limit, large negative jumps strongly indicate "
            "unadjusted corporate actions (bonus shares, right shares, cash dividends) rather than pure market moves."
        )
    if company_cov["observations"].min() != company_cov["observations"].max():
        warnings.append(
            f"Heterogeneous company coverage: observations per stock range from "
            f"{int(company_cov['observations'].min())} to {int(company_cov['observations'].max())}."
        )

    audit: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_summary": {
            "num_csv_files": len(files),
            "num_companies": int(company_cov["_sym"].nunique()),
            "total_rows": int(len(df)),
            "num_columns": int(len(dtype_report)),
            "columns": list(dtype_report.keys()),
            "earliest_date": str(unique_dates.min().date()) if len(unique_dates) else None,
            "latest_date": str(unique_dates.max().date()) if len(unique_dates) else None,
            "unique_trading_sessions": int(len(unique_dates)),
            "median_sessions_per_full_year": median_sessions_per_year,
            "invalid_date_rows": invalid_dates,
            "precomputed_technical_indicators_present": len(present_tech_cols) > 0,
            "precomputed_technical_columns": present_tech_cols,
            "corporate_action_adjustment_assessment": (
                "Prices appear unadjusted for at least some corporate actions (bonus/right shares), "
                f"evidenced by {extreme_negative_gt_15:,} single-day drops exceeding -15% despite NEPSE's +/-10% circuit limit."
                if extreme_negative_gt_15 > 0
                else "No obvious unadjusted corporate-action price drops >15% detected."
            ),
        },
        "ticker_consistency": {
            "inconsistent_casing_or_whitespace": inconsistent_tickers,
            "file_name_vs_symbol_mismatch": file_vs_symbol_mismatch,
        },
        "duplicate_report": {
            "exact_duplicate_rows": exact_duplicates,
            "duplicate_symbol_date_rows": duplicate_symbol_dates,
        },
        "ohlc_and_price_validation": ohlc_report,
        "extreme_returns_report": {
            "threshold": CONFIG.extreme_return_threshold,
            "total_extreme_returns": extreme_count,
            "positive_extreme_returns": extreme_positive_gt_15,
            "negative_extreme_returns": extreme_negative_gt_15,
            "top_10_examples": top_extremes,
        },
        "precomputed_indicator_audit": {
            "first_day_rsi_14_non_null_companies": first_day_rsi_non_null,
        },
        "missing_value_report": missing_report,
        "data_type_report": dtype_report,
        "date_coverage_by_year": {str(k): int(v) for k, v in sessions_per_year.items()},
        "company_coverage_summary": {
            "min_observations": int(company_cov["observations"].min()),
            "median_observations": float(company_cov["observations"].median()),
            "mean_observations": round(float(company_cov["observations"].mean()), 2),
            "max_observations": int(company_cov["observations"].max()),
            "companies_with_ge_250_sessions": int((company_cov["observations"] >= 250).sum()),
            "companies_with_ge_1000_sessions": int((company_cov["observations"] >= 1000).sum()),
            "top_5_most_covered": company_cov.sort_values("observations", ascending=False)
            .head(5)
            .assign(
                first_date=lambda x: x["first_date"].dt.strftime("%Y-%m-%d"),
                last_date=lambda x: x["last_date"].dt.strftime("%Y-%m-%d"),
            )
            .to_dict(orient="records"),
            "bottom_5_least_covered": company_cov.sort_values("observations", ascending=True)
            .head(5)
            .assign(
                first_date=lambda x: x["first_date"].dt.strftime("%Y-%m-%d"),
                last_date=lambda x: x["last_date"].dt.strftime("%Y-%m-%d"),
            )
            .to_dict(orient="records"),
        },
        "data_quality_warnings": warnings,
    }

    json_path = out_dir / "data_audit.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    md_path = out_dir / "data_audit.md"
    md_path.write_text(_render_audit_markdown(audit), encoding="utf-8")
    logger.info("Data audit complete. Reports saved to %s and %s", json_path, md_path)
    return audit


def _render_audit_markdown(audit: dict[str, Any]) -> str:
    s = audit["dataset_summary"]
    o = audit["ohlc_and_price_validation"]
    d = audit["duplicate_report"]
    e = audit["extreme_returns_report"]
    c = audit["company_coverage_summary"]

    lines = [
        "# NEPSE Dataset Audit Report",
        "",
        f"**Generated (UTC):** {audit['generated_at_utc']}",
        "",
        "## 1. Dataset Summary",
        f"- **CSV Files:** {s['num_csv_files']}",
        f"- **Unique Companies:** {s['num_companies']}",
        f"- **Total Rows:** {s['total_rows']:,}",
        f"- **Columns:** {s['num_columns']}",
        f"- **Date Range:** {s['earliest_date']} to {s['latest_date']}",
        f"- **Unique Trading Sessions:** {s['unique_trading_sessions']:,}",
        f"- **Median Trading Sessions per Full Year:** {s['median_sessions_per_full_year']}",
        f"- **Precomputed Technical Indicators Present:** {s['precomputed_technical_indicators_present']}",
        f"- **Corporate Action Assessment:** {s['corporate_action_adjustment_assessment']}",
        "",
        "## 2. Data Quality Warnings",
    ]
    for w in audit["data_quality_warnings"]:
        lines.append(f"- {w}")

    lines.extend([
        "",
        "## 3. OHLC, Price & Volume Validation",
        f"- Zero/Negative Open: {o['zero_or_negative_open']:,}",
        f"- Zero/Negative High: {o['zero_or_negative_high']:,}",
        f"- Zero/Negative Low: {o['zero_or_negative_low']:,}",
        f"- Zero/Negative Close: {o['zero_or_negative_close']:,}",
        f"- Zero Volume Sessions: {o['zero_volume']:,}",
        f"- Negative Volume Sessions: {o['negative_volume']:,}",
        f"- Any OHLC Relationship Violation: {o['any_ohlc_violation']:,} "
        f"(high < low: {o['high_lt_low']:,}, high < open: {o['high_lt_open']:,}, "
        f"high < close: {o['high_lt_close']:,}, low > open: {o['low_gt_open']:,}, low > close: {o['low_gt_close']:,})",
        "",
        "## 4. Duplicate Report",
        f"- Exact Duplicate Rows: {d['exact_duplicate_rows']:,}",
        f"- Duplicate (Symbol, Date) Rows: {d['duplicate_symbol_date_rows']:,}",
        "",
        "## 5. Extreme Returns (> +/-15%)",
        f"- Total Extreme Returns: {e['total_extreme_returns']:,} "
        f"(Positive: {e['positive_extreme_returns']:,}, Negative: {e['negative_extreme_returns']:,})",
        "",
        "## 6. Company Coverage",
        f"- Min / Median / Max Observations per Stock: {c['min_observations']} / {c['median_observations']} / {c['max_observations']}",
        f"- Companies with >= 250 sessions: {c['companies_with_ge_250_sessions']}",
        f"- Companies with >= 1,000 sessions: {c['companies_with_ge_1000_sessions']}",
        "",
        "## 7. Missing Value Summary",
        "| Column | Missing Count | Missing % |",
        "| --- | ---: | ---: |",
    ])
    for col, info in audit["missing_value_report"].items():
        lines.append(f"| `{col}` | {info['missing_count']:,} | {info['missing_pct']:.2f}% |")

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    run_data_audit()
