"""Return analysis and custom equal-weighted NEPSE market proxy."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def compute_return_series(df: pd.DataFrame) -> pd.DataFrame:
    """Compute simple and logarithmic daily returns strictly within each symbol."""
    out = df.sort_values(["symbol", "date"], kind="mergesort").copy()
    prev_close = out.groupby("symbol")["close"].shift(1)
    out["daily_return"] = (out["close"] / prev_close) - 1.0
    out["log_return"] = np.log(out["close"] / prev_close)
    return out


def compute_equal_weighted_proxy(df: pd.DataFrame) -> pd.DataFrame:
    """Build a clearly labeled Custom Equal-Weighted Market Proxy from daily stock returns.

    Never averages raw stock prices. Aggregates daily simple returns across all active
    stocks on each trading session and compounds from a base index of 100.0.
    """
    valid = df.dropna(subset=["daily_return"]).copy()
    daily = (
        valid.groupby("date")
        .agg(
            ew_proxy_return=("daily_return", "mean"),
            ew_proxy_median_return=("daily_return", "median"),
            ew_proxy_log_return=("log_return", "mean"),
            active_stocks=("symbol", "nunique"),
            total_volume=("volume", "sum"),
            total_turnover=("turnover", "sum") if "turnover" in valid.columns else ("volume", "sum"),
            advancing_stocks=("daily_return", lambda s: int((s > 0).sum())),
            declining_stocks=("daily_return", lambda s: int((s < 0).sum())),
        )
        .sort_index()
        .reset_index()
    )
    daily["advance_ratio"] = daily["advancing_stocks"] / daily["active_stocks"].replace(0, np.nan)
    daily["ew_proxy_index"] = 100.0 * (1.0 + daily["ew_proxy_return"]).cumprod()
    return daily


def _max_consecutive_streak(mask: pd.Series) -> int:
    """Compute longest consecutive True streak in a boolean series."""
    if mask.empty:
        return 0
    groups = (~mask).cumsum()
    streaks = mask.groupby(groups).sum()
    return int(streaks.max()) if not streaks.empty else 0


def summarize_returns(df: pd.DataFrame) -> dict[str, Any]:
    """Compute market-wide and per-stock return distribution summaries."""
    valid = df.dropna(subset=["daily_return", "log_return"]).copy()
    r = valid["daily_return"]
    lr = valid["log_return"]

    # Per-company performance summary
    stock_rows = []
    for sym, grp in valid.groupby("symbol"):
        gr = grp["daily_return"]
        cum_ret = float((1.0 + gr).prod() - 1.0)
        stock_rows.append(
            {
                "symbol": sym,
                "sessions": int(len(gr)),
                "mean_daily_return": float(gr.mean()),
                "median_daily_return": float(gr.median()),
                "std_daily_return": float(gr.std(ddof=1)),
                "skewness": float(stats.skew(gr, bias=False)) if len(gr) > 2 else np.nan,
                "excess_kurtosis": float(stats.kurtosis(gr, fisher=True, bias=False)) if len(gr) > 3 else np.nan,
                "positive_pct": float((gr > 0).mean() * 100.0),
                "negative_pct": float((gr < 0).mean() * 100.0),
                "zero_pct": float((gr == 0).mean() * 100.0),
                "max_pos_streak": _max_consecutive_streak(gr > 0),
                "max_neg_streak": _max_consecutive_streak(gr < 0),
                "cumulative_return": cum_ret,
                "min_daily_return": float(gr.min()),
                "max_daily_return": float(gr.max()),
            }
        )
    stock_summary = pd.DataFrame(stock_rows)

    # Monthly & annual proxy summaries
    proxy = compute_equal_weighted_proxy(df)
    proxy["year"] = proxy["date"].dt.year
    proxy["month"] = proxy["date"].dt.month

    annual = (
        proxy.groupby("year")
        .agg(
            sessions=("ew_proxy_return", "count"),
            compounded_return=("ew_proxy_return", lambda s: float((1.0 + s).prod() - 1.0)),
            mean_daily_return=("ew_proxy_return", "mean"),
            daily_volatility=("ew_proxy_return", "std"),
            total_volume=("total_volume", "sum"),
        )
        .reset_index()
    )
    monthly = (
        proxy.groupby("month")
        .agg(
            sessions=("ew_proxy_return", "count"),
            mean_daily_return=("ew_proxy_return", "mean"),
            median_daily_return=("ew_proxy_return", "median"),
            daily_volatility=("ew_proxy_return", "std"),
        )
        .reset_index()
    )

    return {
        "overall_pooled_simple_return": {
            "n_observations": int(len(r)),
            "mean": float(r.mean()),
            "median": float(r.median()),
            "std": float(r.std(ddof=1)),
            "skewness": float(stats.skew(r, bias=False)),
            "excess_kurtosis": float(stats.kurtosis(r, fisher=True, bias=False)),
            "positive_pct": float((r > 0).mean() * 100.0),
            "negative_pct": float((r < 0).mean() * 100.0),
            "zero_pct": float((r == 0).mean() * 100.0),
            "p01": float(r.quantile(0.01)),
            "p05": float(r.quantile(0.05)),
            "p95": float(r.quantile(0.95)),
            "p99": float(r.quantile(0.99)),
        },
        "overall_pooled_log_return": {
            "mean": float(lr.mean()),
            "median": float(lr.median()),
            "std": float(lr.std(ddof=1)),
            "skewness": float(stats.skew(lr, bias=False)),
            "excess_kurtosis": float(stats.kurtosis(lr, fisher=True, bias=False)),
            "mean_abs_diff_vs_simple": float((r - lr).abs().mean()),
        },
        "equal_weighted_proxy_summary": {
            "label": "Custom Equal-Weighted Proxy (Mean Daily Return of Active Stocks, Base=100)",
            "sessions": int(len(proxy)),
            "start_date": str(proxy["date"].min().date()),
            "end_date": str(proxy["date"].max().date()),
            "mean_daily_return": float(proxy["ew_proxy_return"].mean()),
            "std_daily_return": float(proxy["ew_proxy_return"].std(ddof=1)),
            "final_index_level": float(proxy["ew_proxy_index"].iloc[-1]),
            "simultaneous_gain_days_ge_75pct": int((proxy["advance_ratio"] >= 0.75).sum()),
            "simultaneous_loss_days_le_25pct": int((proxy["advance_ratio"] <= 0.25).sum()),
        },
        "top_10_cumulative_return": stock_summary.sort_values("cumulative_return", ascending=False)
        .head(10)
        .to_dict(orient="records"),
        "bottom_10_cumulative_return": stock_summary.sort_values("cumulative_return", ascending=True)
        .head(10)
        .to_dict(orient="records"),
        "annual_proxy_summary": annual.to_dict(orient="records"),
        "monthly_proxy_summary": monthly.to_dict(orient="records"),
    }
