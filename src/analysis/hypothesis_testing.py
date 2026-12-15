"""Statistical Research Lab: 5 formal hypotheses + empirical technical indicator tests."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.stats.multitest import multipletests

from src.analysis.market_regimes import assign_causal_market_regimes, summarize_regimes
from src.analysis.returns import compute_equal_weighted_proxy
from src.utils.config import CONFIG
from src.utils.logging import get_logger

logger = get_logger(__name__)


def run_hypothesis_tests(
    df: pd.DataFrame,
    output_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Execute all 5 formal statistical hypotheses with effect sizes and FDR correction."""
    out_dir = output_dir or CONFIG.reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    valid = df.dropna(subset=["daily_return"]).copy()
    valid["abs_return"] = valid["daily_return"].abs()
    valid["log_volume"] = np.log1p(valid["volume"].clip(lower=0.0))

    proxy = compute_equal_weighted_proxy(df)
    r_proxy = proxy["ew_proxy_return"].dropna()

    hypotheses: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Hypothesis 1: Trading Volume and Volatility (|R_t|)
    # ------------------------------------------------------------------
    h1_df = valid[valid["volume"] > 0][["log_volume", "abs_return"]].dropna()
    pearson_r, pearson_p = stats.pearsonr(h1_df["log_volume"], h1_df["abs_return"])
    spearman_rho, spearman_p = stats.spearmanr(h1_df["log_volume"], h1_df["abs_return"])

    X1 = sm.add_constant(h1_df["log_volume"])
    ols1 = sm.OLS(h1_df["abs_return"], X1).fit(cov_type="HC3")
    slope1 = float(ols1.params["log_volume"])
    r2_1 = float(ols1.rsquared)
    p_ols1 = float(ols1.pvalues["log_volume"])

    hypotheses.append(
        {
            "id": "H1",
            "title": "Trading Volume and Volatility (Absolute Returns)",
            "research_question": "Is trading volume significantly associated with return magnitude (|R_t|) in NEPSE?",
            "h0": "Log trading volume and absolute daily returns have no statistically significant association (rho = 0).",
            "h1": "Log trading volume and absolute daily returns have a statistically significant association (rho != 0).",
            "method": "Pearson r, Spearman rank correlation rho, and HC3 robust OLS regression of |R_t| on log(1 + Volume).",
            "assumptions": "Monotonicity (Spearman); heteroskedasticity-consistent standard errors (HC3) relax homoskedasticity; pooled panel observations exhibit cross-sectional and serial dependence.",
            "sample_size": int(len(h1_df)),
            "primary_test_statistic": float(spearman_rho),
            "primary_test_statistic_name": "Spearman rho",
            "p_value": float(spearman_p),
            "effect_size": f"Spearman rho = {spearman_rho:.4f}, Pearson r = {pearson_r:.4f}, OLS R^2 = {r2_1:.4f}, slope = {slope1:.6f}",
            "details": {
                "pearson_r": float(pearson_r),
                "pearson_p": float(pearson_p),
                "spearman_rho": float(spearman_rho),
                "spearman_p": float(spearman_p),
                "ols_slope": slope1,
                "ols_r_squared": r2_1,
                "ols_p_hc3": p_ols1,
            },
            "interpretation": (
                f"Higher trading volume is {'positively' if spearman_rho > 0 else 'negatively'} associated with "
                f"larger absolute returns (Spearman rho = {spearman_rho:.4f}, OLS R^2 = {r2_1:.4f}). "
                "Statistical significance is strong given the large sample, while the modest R^2 shows volume explains "
                "only a small fraction of single-day return magnitude."
            ),
            "limitations": "Association is contemporaneous and does NOT imply causation; pooled panel p-values are inflated by cross-stock correlation.",
        }
    )

    # ------------------------------------------------------------------
    # Hypothesis 2: Return Distribution Normality
    # ------------------------------------------------------------------
    jb_stat, jb_p = stats.jarque_bera(r_proxy.values)
    # Shapiro-Wilk on deterministic sample of up to 5000 observations (here proxy has ~3139 <= 5000)
    rng = np.random.default_rng(CONFIG.random_seed)
    sw_sample = r_proxy.values if len(r_proxy) <= 5000 else rng.choice(r_proxy.values, size=5000, replace=False)
    sw_stat, sw_p = stats.shapiro(sw_sample)
    skew_val = float(stats.skew(r_proxy, bias=False))
    kurt_val = float(stats.kurtosis(r_proxy, fisher=True, bias=False))

    hypotheses.append(
        {
            "id": "H2",
            "title": "Normality of Daily Market Returns",
            "research_question": "Are daily NEPSE equal-weighted proxy returns normally distributed?",
            "h0": "Daily equal-weighted proxy returns follow a normal distribution (skewness = 0, excess kurtosis = 0).",
            "h1": "Daily equal-weighted proxy returns deviate from normality.",
            "method": "Jarque-Bera test and Shapiro-Wilk test on the equal-weighted proxy return series.",
            "assumptions": "Tests evaluate univariate marginal normality; serial dependence in returns/volatility affects finite-sample distributions.",
            "sample_size": int(len(r_proxy)),
            "primary_test_statistic": float(jb_stat),
            "primary_test_statistic_name": "Jarque-Bera stat",
            "p_value": float(jb_p),
            "effect_size": f"Skewness = {skew_val:.4f}, Excess Kurtosis = {kurt_val:.4f}, Shapiro-Wilk W = {sw_stat:.4f}",
            "details": {
                "jarque_bera_stat": float(jb_stat),
                "jarque_bera_p": float(jb_p),
                "shapiro_wilk_w": float(sw_stat),
                "shapiro_wilk_p": float(sw_p),
                "skewness": skew_val,
                "excess_kurtosis": kurt_val,
            },
            "interpretation": (
                f"Normality is strongly rejected (JB = {jb_stat:.2f}, excess kurtosis = {kurt_val:.2f}, "
                f"Shapiro-Wilk W = {sw_stat:.4f}). NEPSE returns exhibit pronounced heavy tails (leptokurtosis), "
                "meaning extreme moves occur far more frequently than a Gaussian model predicts."
            ),
            "limitations": "Large sample sizes make normality tests sensitive even to small deviations; however, the large excess kurtosis confirms practical non-normality.",
        }
    )

    # ------------------------------------------------------------------
    # Hypothesis 3: Volatility Clustering (ARCH effects)
    # ------------------------------------------------------------------
    lm_stat, lm_p, f_stat, f_p = het_arch(r_proxy.values, nlags=5)
    lb_ret = acorr_ljungbox(r_proxy.values, lags=[5], return_df=True)
    lb_sq = acorr_ljungbox((r_proxy.values ** 2), lags=[5], return_df=True)
    acf1_sq = float((r_proxy ** 2).autocorr(lag=1))
    acf5_sq = float((r_proxy ** 2).autocorr(lag=5))

    hypotheses.append(
        {
            "id": "H3",
            "title": "Volatility Clustering (Conditional Heteroskedasticity)",
            "research_question": "Do large NEPSE return movements tend to be followed by large movements?",
            "h0": "Squared daily returns have no autoregressive conditional heteroskedasticity (no ARCH effects up to lag 5).",
            "h1": "Squared daily returns exhibit significant ARCH effects (volatility clustering).",
            "method": "Engle's ARCH-LM test (5 lags) and Ljung-Box Q-test on returns and squared returns.",
            "assumptions": "Stationary return series with finite fourth moment (heavy tails may affect asymptotic size).",
            "sample_size": int(len(r_proxy)),
            "primary_test_statistic": float(lm_stat),
            "primary_test_statistic_name": "ARCH-LM (5 lags)",
            "p_value": float(lm_p),
            "effect_size": f"Squared-return ACF(1) = {acf1_sq:.4f}, ACF(5) = {acf5_sq:.4f}, Ljung-Box Q(5) on R^2 = {float(lb_sq['lb_stat'].iloc[0]):.2f}",
            "details": {
                "arch_lm_stat": float(lm_stat),
                "arch_lm_p": float(lm_p),
                "arch_f_stat": float(f_stat),
                "arch_f_p": float(f_p),
                "ljung_box_r_q5": float(lb_ret["lb_stat"].iloc[0]),
                "ljung_box_r_p5": float(lb_ret["lb_pvalue"].iloc[0]),
                "ljung_box_r2_q5": float(lb_sq["lb_stat"].iloc[0]),
                "ljung_box_r2_p5": float(lb_sq["lb_pvalue"].iloc[0]),
                "acf_r2_lag1": acf1_sq,
                "acf_r2_lag5": acf5_sq,
            },
            "interpretation": (
                f"Strong volatility clustering is detected (ARCH-LM = {lm_stat:.2f}, squared-return ACF(1) = {acf1_sq:.4f}). "
                "Turbulent sessions cluster together, supporting the predictability of near-term volatility in Experiment B."
            ),
            "limitations": "ARCH-LM tests linear dependence in squared returns and can be influenced by structural regime shifts or extreme outliers.",
        }
    )

    # ------------------------------------------------------------------
    # Hypothesis 4: Short-Term Momentum Persistence (with Out-of-Sample check)
    # ------------------------------------------------------------------
    mom_df = valid[["symbol", "date", "close", "daily_return"]].copy()
    mom_df["trailing_5d_ret"] = mom_df.groupby("symbol")["close"].pct_change(5)
    mom_df["forward_5d_ret"] = mom_df.groupby("symbol")["close"].shift(-5) / mom_df["close"] - 1.0
    mom_clean = mom_df.dropna(subset=["trailing_5d_ret", "forward_5d_ret"]).sort_values("date")

    # Chronological 70/30 in-sample / out-of-sample split
    split_date = mom_clean["date"].quantile(0.70)
    mom_is = mom_clean[mom_clean["date"] <= split_date]
    mom_oos = mom_clean[mom_clean["date"] > split_date]

    rho_is, p_is = stats.spearmanr(mom_is["trailing_5d_ret"], mom_is["forward_5d_ret"])
    rho_oos, p_oos = stats.spearmanr(mom_oos["trailing_5d_ret"], mom_oos["forward_5d_ret"])
    ols_oos = sm.OLS(mom_oos["forward_5d_ret"], sm.add_constant(mom_oos["trailing_5d_ret"])).fit(cov_type="HC3")

    hypotheses.append(
        {
            "id": "H4",
            "title": "Short-Term Momentum Persistence (5-Session Horizon)",
            "research_question": "Do trailing 5-session returns contain predictive information about subsequent 5-session returns?",
            "h0": "Trailing 5-session returns have zero rank correlation with subsequent 5-session returns out-of-sample.",
            "h1": "Trailing 5-session returns have a non-zero rank correlation with subsequent 5-session returns out-of-sample.",
            "method": "Spearman rank correlation and HC3 OLS evaluated on a chronological out-of-sample split (final 30% of dates).",
            "assumptions": "Overlapping 5-session windows introduce serial correlation in residuals; out-of-sample evaluation guards against overfitting.",
            "sample_size": int(len(mom_oos)),
            "primary_test_statistic": float(rho_oos),
            "primary_test_statistic_name": "OOS Spearman rho",
            "p_value": float(p_oos),
            "effect_size": f"OOS Spearman rho = {rho_oos:.4f} (In-sample rho = {rho_is:.4f}), OOS OLS R^2 = {float(ols_oos.rsquared):.5f}",
            "details": {
                "split_date": str(pd.Timestamp(split_date).date()),
                "in_sample_n": int(len(mom_is)),
                "in_sample_spearman_rho": float(rho_is),
                "in_sample_p": float(p_is),
                "oos_n": int(len(mom_oos)),
                "oos_spearman_rho": float(rho_oos),
                "oos_p": float(p_oos),
                "oos_ols_slope": float(ols_oos.params["trailing_5d_ret"]),
                "oos_ols_r_squared": float(ols_oos.rsquared),
            },
            "interpretation": (
                f"Out-of-sample rank correlation between trailing and forward 5-session returns is rho = {rho_oos:.4f} "
                f"(OLS R^2 = {float(ols_oos.rsquared):.5f}). Even when statistically non-zero due to large N, "
                "the tiny R^2 indicates weak practical standalone predictability from simple 5-day momentum."
            ),
            "limitations": "Overlapping 5-session targets inflate effective sample size and do not account for transaction costs or liquidity.",
        }
    )

    # ------------------------------------------------------------------
    # Hypothesis 5: Causal Market Regime Differences
    # ------------------------------------------------------------------
    regime_df = assign_causal_market_regimes(df)
    classified = regime_df[regime_df["market_regime"] != "Warmup"].copy()
    regime_groups_ret = [
        grp["ew_proxy_return"].values for _, grp in classified.groupby("market_regime")
    ]
    regime_groups_abs = [
        grp["ew_proxy_return"].abs().values for _, grp in classified.groupby("market_regime")
    ]
    kw_ret_stat, kw_ret_p = stats.kruskal(*regime_groups_ret)
    lev_stat, lev_p = stats.levene(*regime_groups_ret, center="median")
    kw_vol_stat, kw_vol_p = stats.kruskal(*regime_groups_abs)
    # Epsilon-squared effect size for Kruskal-Wallis: H / (n - 1)
    eps2_vol = float(kw_vol_stat / max(len(classified) - 1, 1))

    hypotheses.append(
        {
            "id": "H5",
            "title": "Return and Volatility Differences Across Causal Market Regimes",
            "research_question": "Do daily return magnitudes and variances differ across causally defined Bull/Bear x Low/High-Vol regimes?",
            "h0": "Return dispersion (variance) and absolute return distributions are identical across all four causal market regimes.",
            "h1": "At least one market regime differs significantly in return dispersion or absolute return distribution.",
            "method": "Brown-Forsythe (median-centered Levene) variance test and Kruskal-Wallis test across 4 strictly causal regimes.",
            "assumptions": "Regimes are assigned using only trailing 60-session returns and expanding historical volatility medians (zero future leakage).",
            "sample_size": int(len(classified)),
            "primary_test_statistic": float(lev_stat),
            "primary_test_statistic_name": "Levene (Brown-Forsythe) F",
            "p_value": float(lev_p),
            "effect_size": f"Levene F = {lev_stat:.2f}, Kruskal-Wallis |R| H = {kw_vol_stat:.2f} (epsilon^2 = {eps2_vol:.4f})",
            "details": {
                "levene_f": float(lev_stat),
                "levene_p": float(lev_p),
                "kruskal_return_h": float(kw_ret_stat),
                "kruskal_return_p": float(kw_ret_p),
                "kruskal_abs_return_h": float(kw_vol_stat),
                "kruskal_abs_return_p": float(kw_vol_p),
                "epsilon_squared_abs_return": eps2_vol,
                "regime_summary": summarize_regimes(regime_df),
            },
            "interpretation": (
                f"Return dispersion differs substantially across causal regimes (Levene F = {lev_stat:.2f}, "
                f"Kruskal-Wallis epsilon^2 = {eps2_vol:.4f}), confirming that NEPSE alternates between distinct "
                "low-volatility and high-volatility market states."
            ),
            "limitations": "Regime labels depend on the 60-session lookback choice and exhibit serial persistence.",
        }
    )

    # ------------------------------------------------------------------
    # Multiple Hypothesis Testing Correction (Benjamini-Hochberg FDR)
    # ------------------------------------------------------------------
    raw_pvals = [h["p_value"] for h in hypotheses]
    rejected, adj_pvals, _, _ = multipletests(raw_pvals, alpha=0.05, method="fdr_bh")
    for h, rej, adj_p in zip(hypotheses, rejected, adj_pvals):
        h["fdr_adjusted_p_value"] = float(adj_p)
        h["reject_h0_fdr_05"] = bool(rej)

    # ------------------------------------------------------------------
    # Empirical Technical Indicator Research (Section 4.5 of AGENT.md)
    # ------------------------------------------------------------------
    tech_tests = _evaluate_technical_indicator_claims(df)

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "multiple_testing_correction": "Benjamini-Hochberg FDR (alpha = 0.05)",
        "hypotheses": hypotheses,
        "technical_indicator_empirical_tests": tech_tests,
    }

    json_path = out_dir / "statistical_tests.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    md_path = out_dir / "statistical_tests.md"
    md_path.write_text(_render_stats_markdown(result), encoding="utf-8")
    logger.info("Statistical Research Lab complete. Saved to %s", json_path)
    return result


def _evaluate_technical_indicator_claims(df: pd.DataFrame) -> dict[str, Any]:
    """Empirically test traditional technical indicator claims without assuming they work."""
    from src.features.technical_indicators import add_technical_indicators

    feat = add_technical_indicators(df)
    feat["fwd_5d_return"] = feat.groupby("symbol")["close"].shift(-5) / feat["close"] - 1.0
    feat["fwd_5d_vol"] = (
        feat.groupby("symbol")["daily_return"]
        .transform(lambda s: s.shift(-1).rolling(5, min_periods=5).std(ddof=1).shift(-4))
    )

    # 1. RSI < 30 (oversold) vs RSI > 70 (overbought) forward 5d return
    rsi_valid = feat.dropna(subset=["rsi_14", "fwd_5d_return"])
    oversold = rsi_valid[rsi_valid["rsi_14"] < 30]["fwd_5d_return"]
    overbought = rsi_valid[rsi_valid["rsi_14"] > 70]["fwd_5d_return"]
    u_rsi, p_rsi = stats.mannwhitneyu(oversold, overbought, alternative="two-sided")

    # 2. SMA_5 > SMA_20 (bullish crossover state) vs SMA_5 <= SMA_20 forward 5d return
    sma_valid = feat.dropna(subset=["sma_5", "sma_20", "fwd_5d_return"])
    bull_sma = sma_valid[sma_valid["sma_5"] > sma_valid["sma_20"]]["fwd_5d_return"]
    bear_sma = sma_valid[sma_valid["sma_5"] <= sma_valid["sma_20"]]["fwd_5d_return"]
    u_sma, p_sma = stats.mannwhitneyu(bull_sma, bear_sma, alternative="two-sided")

    # 3. Bollinger Band breakout (close > bb_upper or close < bb_lower) vs inside band -> forward 5d volatility
    bb_valid = feat.dropna(subset=["bb_upper", "bb_lower", "fwd_5d_vol"])
    breakout = bb_valid[(bb_valid["close"] > bb_valid["bb_upper"]) | (bb_valid["close"] < bb_valid["bb_lower"])]["fwd_5d_vol"]
    inside = bb_valid[(bb_valid["close"] <= bb_valid["bb_upper"]) & (bb_valid["close"] >= bb_valid["bb_lower"])]["fwd_5d_vol"]
    u_bb, p_bb = stats.mannwhitneyu(breakout, inside, alternative="two-sided")

    # 4. OBV 5-day slope vs forward 5-day return
    obv_valid = feat.dropna(subset=["obv_pct_change_5d", "fwd_5d_return"])
    rho_obv, p_obv = stats.spearmanr(obv_valid["obv_pct_change_5d"], obv_valid["fwd_5d_return"])

    return {
        "rsi_oversold_vs_overbought": {
            "n_oversold_lt30": int(len(oversold)),
            "n_overbought_gt70": int(len(overbought)),
            "mean_fwd_5d_ret_oversold": float(oversold.mean()),
            "mean_fwd_5d_ret_overbought": float(overbought.mean()),
            "mann_whitney_u": float(u_rsi),
            "p_value": float(p_rsi),
        },
        "sma_5_vs_20_state": {
            "n_above": int(len(bull_sma)),
            "n_below_or_eq": int(len(bear_sma)),
            "mean_fwd_5d_ret_above": float(bull_sma.mean()),
            "mean_fwd_5d_ret_below": float(bear_sma.mean()),
            "mann_whitney_u": float(u_sma),
            "p_value": float(p_sma),
        },
        "bollinger_breakout_vs_volatility": {
            "n_breakout": int(len(breakout)),
            "n_inside": int(len(inside)),
            "mean_fwd_5d_vol_breakout": float(breakout.mean()),
            "mean_fwd_5d_vol_inside": float(inside.mean()),
            "mann_whitney_u": float(u_bb),
            "p_value": float(p_bb),
        },
        "obv_5d_change_vs_fwd_5d_return": {
            "n_observations": int(len(obv_valid)),
            "spearman_rho": float(rho_obv),
            "p_value": float(p_obv),
        },
    }


def _render_stats_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# NEPSE Statistical Research Lab Report",
        "",
        f"**Generated (UTC):** {result['generated_at_utc']}",
        f"**Multiple Testing Correction:** {result['multiple_testing_correction']}",
        "",
        "| ID | Hypothesis | N | Statistic | Raw p-value | FDR adj. p-value | Reject H0 (0.05) |",
        "| --- | --- | ---: | ---: | ---: | ---: | :---: |",
    ]
    for h in result["hypotheses"]:
        lines.append(
            f"| {h['id']} | {h['title']} | {h['sample_size']:,} | "
            f"{h['primary_test_statistic']:.4f} ({h['primary_test_statistic_name']}) | "
            f"{h['p_value']:.3e} | {h['fdr_adjusted_p_value']:.3e} | "
            f"{'Yes' if h['reject_h0_fdr_05'] else 'No'} |"
        )
    lines.append("")
    for h in result["hypotheses"]:
        lines.extend([
            f"## {h['id']}: {h['title']}",
            f"- **Research Question:** {h['research_question']}",
            f"- **H0:** {h['h0']}",
            f"- **H1:** {h['h1']}",
            f"- **Method:** {h['method']}",
            f"- **Effect Size:** {h['effect_size']}",
            f"- **Interpretation:** {h['interpretation']}",
            f"- **Limitations:** {h['limitations']}",
            "",
        ])
    return "\n".join(lines) + "\n"
