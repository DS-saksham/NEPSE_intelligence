"""Correlation, rolling correlation, hierarchical clustering, and diversification analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from src.analysis.returns import compute_equal_weighted_proxy
from src.utils.config import CONFIG


def build_return_pivot(
    df: pd.DataFrame,
    min_sessions: int = CONFIG.min_sessions_for_correlation,
    top_n_liquid: int = 30,
) -> pd.DataFrame:
    """Pivot daily returns into a (date x symbol) matrix for well-covered liquid stocks."""
    valid = df.dropna(subset=["daily_return"]).copy()
    stats_df = (
        valid.groupby("symbol")
        .agg(sessions=("daily_return", "count"), mean_volume=("volume", "mean"))
        .reset_index()
    )
    eligible = stats_df[stats_df["sessions"] >= min_sessions].sort_values(
        "mean_volume", ascending=False
    )
    selected = eligible.head(top_n_liquid)["symbol"].tolist()
    pivot = valid[valid["symbol"].isin(selected)].pivot_table(
        index="date", columns="symbol", values="daily_return", aggfunc="last"
    )
    return pivot.sort_index()


def compute_rolling_pair_correlation(
    df: pd.DataFrame,
    symbol_a: str,
    symbol_b: str,
    window: int = 60,
) -> pd.DataFrame:
    """Compute causal rolling Pearson correlation between two stocks."""
    sub = df[df["symbol"].isin([symbol_a, symbol_b])].pivot_table(
        index="date", columns="symbol", values="daily_return", aggfunc="last"
    ).dropna()
    if symbol_a not in sub.columns or symbol_b not in sub.columns:
        return pd.DataFrame(columns=["date", "rolling_corr"])
    rc = sub[symbol_a].rolling(window=window, min_periods=window).corr(sub[symbol_b])
    return pd.DataFrame({"date": rc.index, "rolling_corr": rc.values}).dropna()


def analyze_correlations(df: pd.DataFrame, top_n: int = 30) -> dict[str, Any]:
    """Compute Pearson/Spearman correlations, tail correlations, clusters, and diversification study."""
    pivot = build_return_pivot(df, top_n_liquid=top_n)
    pearson_mat = pivot.corr(method="pearson", min_periods=120)
    spearman_mat = pivot.corr(method="spearman", min_periods=120)

    # Extract upper-triangle pairs
    symbols = list(pearson_mat.columns)
    pairs = []
    for i in range(len(symbols)):
        for j in range(i + 1, len(symbols)):
            val_p = pearson_mat.iloc[i, j]
            val_s = spearman_mat.iloc[i, j]
            if pd.notna(val_p):
                pairs.append(
                    {
                        "stock_a": symbols[i],
                        "stock_b": symbols[j],
                        "pearson_r": float(val_p),
                        "spearman_rho": float(val_s) if pd.notna(val_s) else None,
                    }
                )
    pairs_df = pd.DataFrame(pairs)

    # Correlation during extreme market days (|proxy return| >= 90th percentile) vs normal days
    proxy = compute_equal_weighted_proxy(df).set_index("date")
    aligned = pivot.join(proxy[["ew_proxy_return"]], how="inner")
    thresh = aligned["ew_proxy_return"].abs().quantile(0.90)
    extreme_days = aligned[aligned["ew_proxy_return"].abs() >= thresh].drop(columns=["ew_proxy_return"])
    normal_days = aligned[aligned["ew_proxy_return"].abs() < thresh].drop(columns=["ew_proxy_return"])

    def _mean_off_diag(mat: pd.DataFrame) -> float:
        arr = mat.values
        mask = ~np.eye(arr.shape[0], dtype=bool)
        vals = arr[mask]
        vals = vals[~np.isnan(vals)]
        return float(np.mean(vals)) if len(vals) else float("nan")

    extreme_mean_corr = _mean_off_diag(extreme_days.corr(min_periods=30))
    normal_mean_corr = _mean_off_diag(normal_days.corr(min_periods=60))

    # Hierarchical clustering using Ward linkage on correlation distance sqrt(2 * (1 - r))
    corr_arr = pearson_mat.fillna(0.0).clip(-1.0, 1.0).to_numpy(dtype=float, copy=True)
    np.fill_diagonal(corr_arr, 1.0)
    dist_mat = np.sqrt(np.maximum(0.0, 2.0 * (1.0 - corr_arr)))
    np.fill_diagonal(dist_mat, 0.0)
    condensed = squareform(dist_mat, checks=False)
    Z = linkage(condensed, method="ward")
    cluster_labels = fcluster(Z, t=5, criterion="maxclust")
    clusters: dict[str, list[str]] = {}
    for sym, cid in zip(symbols, cluster_labels):
        clusters.setdefault(f"Cluster_{int(cid)}", []).append(sym)

    # Diversification check: compare 5-stock low-corr basket vs 5-stock high-corr basket vs single-stock avg vol
    complete_pivot = pivot.dropna(axis=1, thresh=int(len(pivot) * 0.6)).fillna(0.0)
    avg_single_vol = float(pivot.std(ddof=1).mean())
    low_corr_stocks = (
        pairs_df.sort_values("pearson_r", ascending=True).head(15)[["stock_a", "stock_b"]].values.ravel()
    )
    low_basket = list(dict.fromkeys([s for s in low_corr_stocks if s in complete_pivot.columns]))[:5]
    high_corr_stocks = (
        pairs_df.sort_values("pearson_r", ascending=False).head(15)[["stock_a", "stock_b"]].values.ravel()
    )
    high_basket = list(dict.fromkeys([s for s in high_corr_stocks if s in complete_pivot.columns]))[:5]

    low_basket_vol = float(pivot[low_basket].mean(axis=1).std(ddof=1)) if low_basket else float("nan")
    high_basket_vol = float(pivot[high_basket].mean(axis=1).std(ddof=1)) if high_basket else float("nan")

    return {
        "analyzed_stocks": symbols,
        "mean_pairwise_pearson": float(pairs_df["pearson_r"].mean()) if not pairs_df.empty else None,
        "median_pairwise_pearson": float(pairs_df["pearson_r"].median()) if not pairs_df.empty else None,
        "mean_pairwise_spearman": float(pairs_df["spearman_rho"].mean()) if not pairs_df.empty else None,
        "top_10_correlated_pairs": pairs_df.sort_values("pearson_r", ascending=False)
        .head(10)
        .to_dict(orient="records"),
        "bottom_10_correlated_pairs": pairs_df.sort_values("pearson_r", ascending=True)
        .head(10)
        .to_dict(orient="records"),
        "tail_correlation_analysis": {
            "extreme_day_threshold_abs_proxy_return": float(thresh),
            "mean_corr_extreme_days": extreme_mean_corr,
            "mean_corr_normal_days": normal_mean_corr,
            "correlation_increase_in_extremes": float(extreme_mean_corr - normal_mean_corr),
        },
        "hierarchical_clusters": clusters,
        "diversification_study": {
            "average_single_stock_daily_vol": avg_single_vol,
            "low_corr_5stock_basket": low_basket,
            "low_corr_5stock_daily_vol": low_basket_vol,
            "high_corr_5stock_basket": high_basket,
            "high_corr_5stock_daily_vol": high_basket_vol,
            "disclaimer": (
                "Historical diversification reduces realized sample volatility, especially when combining "
                "lower-correlated stocks, but correlations rise during market stress and historical "
                "diversification does not guarantee future risk reduction."
            ),
        },
    }
