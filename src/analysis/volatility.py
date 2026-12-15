"""Volatility analysis, rolling realized volatility, and ARCH-LM clustering diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import het_arch

from src.analysis.returns import compute_equal_weighted_proxy
from src.utils.config import CONFIG


def add_rolling_volatility(
    df: pd.DataFrame,
    windows: tuple[int, ...] = CONFIG.volatility_windows,
) -> pd.DataFrame:
    """Compute strictly causal rolling return standard deviation per symbol."""
    out = df.sort_values(["symbol", "date"], kind="mergesort").copy()
    for w in windows:
        out[f"rolling_vol_{w}d"] = (
            out.groupby("symbol")["daily_return"]
            .transform(lambda s: s.rolling(window=w, min_periods=w).std(ddof=1))
        )
    return out


def compute_empirical_annualization_factor(df: pd.DataFrame) -> int:
    """Compute median unique NEPSE trading sessions per full calendar year."""
    unique_dates = pd.to_datetime(df["date"]).drop_duplicates().sort_values()
    counts = unique_dates.dt.year.value_counts().sort_index()
    if len(counts) > 2:
        full_years = counts.iloc[1:-1]
        return int(np.median(full_years.values))
    return CONFIG.default_annualization_days


def analyze_volatility(df: pd.DataFrame) -> dict[str, Any]:
    """Run market-wide and cross-company volatility & clustering analysis."""
    ann_days = compute_empirical_annualization_factor(df)
    ann_sqrt = float(np.sqrt(ann_days))

    proxy = compute_equal_weighted_proxy(df)
    r_proxy = proxy["ew_proxy_return"].dropna()

    # Squared return autocorrelation (lags 1..10) on proxy
    r2_proxy = r_proxy ** 2
    acf_returns = {f"lag_{k}": float(r_proxy.autocorr(lag=k)) for k in range(1, 11)}
    acf_sq_returns = {f"lag_{k}": float(r2_proxy.autocorr(lag=k)) for k in range(1, 11)}

    # ARCH-LM test on equal-weighted proxy
    lm_stat, lm_pval, f_stat, f_pval = het_arch(r_proxy.values, nlags=5)

    # Cross-company volatility ranking
    valid = df.dropna(subset=["daily_return"]).copy()
    comp_vol = (
        valid.groupby("symbol")
        .agg(
            sessions=("daily_return", "count"),
            daily_volatility=("daily_return", "std"),
            mean_abs_return=("daily_return", lambda s: float(s.abs().mean())),
            mean_volume=("volume", "mean"),
        )
        .reset_index()
    )
    comp_vol["annualized_volatility"] = comp_vol["daily_volatility"] * ann_sqrt
    eligible = comp_vol[comp_vol["sessions"] >= CONFIG.min_sessions_for_analysis]

    # Per-company ARCH-LM prevalence (on stocks with >= 250 sessions)
    arch_sig_count = 0
    arch_tested_count = 0
    for sym, grp in valid.groupby("symbol"):
        if len(grp) < 250:
            continue
        try:
            _, pval, _, _ = het_arch(grp["daily_return"].values, nlags=5)
            arch_tested_count += 1
            if pval < 0.05:
                arch_sig_count += 1
        except Exception:
            continue

    # Rolling volatility summary on proxy
    proxy_vol = {}
    for w in CONFIG.volatility_windows:
        rv = r_proxy.rolling(w, min_periods=w).std(ddof=1).dropna()
        proxy_vol[f"{w}d"] = {
            "mean_daily_vol": float(rv.mean()),
            "median_daily_vol": float(rv.median()),
            "max_daily_vol": float(rv.max()),
            "mean_annualized_vol": float(rv.mean() * ann_sqrt),
        }

    return {
        "annualization_convention": {
            "empirical_trading_sessions_per_year": ann_days,
            "scaling_formula": f"daily_std * sqrt({ann_days})",
            "note": "Assumes i.i.d. daily returns; actual volatility clustering causes sqrt(T) scaling to be approximate.",
        },
        "proxy_rolling_volatility": proxy_vol,
        "volatility_clustering": {
            "proxy_return_acf_lags_1_10": acf_returns,
            "proxy_squared_return_acf_lags_1_10": acf_sq_returns,
            "proxy_arch_lm_5lags": {
                "lm_statistic": float(lm_stat),
                "lm_pvalue": float(lm_pval),
                "f_statistic": float(f_stat),
                "f_pvalue": float(f_pval),
                "n_observations": int(len(r_proxy)),
            },
            "individual_stocks_arch_lm_tested": arch_tested_count,
            "individual_stocks_arch_lm_significant_p05": arch_sig_count,
            "individual_stocks_arch_lm_significant_pct": round(
                100.0 * arch_sig_count / max(arch_tested_count, 1), 2
            ),
        },
        "top_10_most_volatile_stocks": eligible.sort_values("daily_volatility", ascending=False)
        .head(10)
        .to_dict(orient="records"),
        "top_10_least_volatile_stocks": eligible.sort_values("daily_volatility", ascending=True)
        .head(10)
        .to_dict(orient="records"),
    }
