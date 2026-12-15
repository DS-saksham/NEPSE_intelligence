# NEPSE Intelligence — Research Findings Report

**Generated (UTC):** 2026-12-15T01:03:53.168062+00:00
> **Disclaimer:** All findings are derived strictly from historical NEPSE data (up to 2025-09-21) for educational and quantitative research purposes only. This platform is NOT financial advice.

## F1: Dataset Coverage, Unadjusted Corporate Actions, and Source Indicator Leakage
- **Research Question:** What is the true quality and structure of the 2012-2025 NEPSE daily stock dataset?
- **Evidence:** Audited 100 CSV files (201,115 rows, 2012-01-01 to 2025-09-21, 3,140 sessions, median 231 sessions/year). Found 15,715 OHLC violations, 278 single-day drops >15% (indicative of unadjusted bonus/right shares), and non-null precomputed RSI_14 on Day 1 for all 100 stocks.
- **Statistical Result:** Deterministic audit across 100% of raw records.
- **Interpretation:** Raw source technical indicators cannot be trusted due to backward-fill/non-causal artifacts; all modeling features were therefore recomputed strictly causally from cleaned OHLCV.
- **Limitations:** Without an official corporate-action ledger, exact dividend/bonus adjustments cannot be reconstructed.

## F2: Heavy-Tailed, Non-Normal Return Distributions
- **Research Question:** Do daily NEPSE returns follow a normal distribution?
- **Evidence:** Pooled simple returns (N=201,014) have mean 0.076%, std 2.82%, skewness 0.681, and excess kurtosis 106.94. Equal-weighted proxy returns exhibit Skewness = 0.3475, Excess Kurtosis = 2.8559, Shapiro-Wilk W = 0.9538.
- **Statistical Result:** H2 Jarque-Bera = 1125.08, FDR adj. p = 1.230e-244 (Reject H0: True).
- **Interpretation:** Gaussian risk models severely underestimate tail risk in NEPSE; extreme market sessions occur much more frequently than predicted by a normal distribution.
- **Limitations:** Pooled excess kurtosis is partially amplified by unadjusted corporate-action price drops.

## F3: Strong Volatility Clustering and Regime Heterogeneity
- **Research Question:** Does NEPSE exhibit volatility clustering and distinct market regimes?
- **Evidence:** Squared equal-weighted proxy returns show lag-1 ACF = 0.3412. 76.8% of tested individual stocks (76/99) show significant ARCH effects (p < 0.05).
- **Statistical Result:** H3 ARCH-LM(5) = 475.70 (FDR p = 2.339e-100); H5 Levene F = 73.76 (FDR p = 6.611e-46).
- **Interpretation:** NEPSE alternates between calm and turbulent regimes; high-volatility sessions strongly cluster in time.
- **Limitations:** ARCH-LM tests linear dependence in squared returns and does not distinguish symmetric vs. asymmetric leverage effects.

## F4: Volume-Volatility Association and Stress-Period Correlation Spikes
- **Research Question:** How do trading volume and cross-stock correlations behave during market moves?
- **Evidence:** Log trading volume correlates with |R_t| at Spearman rho = 0.0883, Pearson r = 0.0776, OLS R^2 = 0.0060, slope = 0.000796. Across top 30 liquid stocks, mean pairwise Pearson correlation is 0.416, rising from 0.255 on normal days to 0.726 during extreme market sessions (+0.471).
- **Statistical Result:** H1 Spearman rho = 0.0883 (FDR p = 0.000e+00).
- **Interpretation:** Higher activity accompanies larger price swings, and cross-stock co-movement intensifies during market stress—reducing diversification benefits precisely when they are most needed.
- **Limitations:** Contemporaneous correlation does not imply causation; historical diversification does not guarantee future risk reduction.

## F5: Modest Out-of-Sample Predictability of 5-Session Return Direction (Experiment A)
- **Research Question:** Can causal OHLCV and technical features reliably classify 5-session return direction?
- **Evidence:** On the untouched chronological test set (2023-08-30 to 2025-09-03, N=44,237), the validation-selected model (Random Forest) achieved ROC-AUC = 0.5056, Accuracy = 53.22%, F1 = 0.2885, vs. Majority Baseline Accuracy = 53.47% (ROC-AUC = 0.5). Top SHAP drivers: sma_5_to_20, hl_pct_range, rolling_ret_20d.
- **Statistical Result:** H4 OOS momentum rank correlation = 0.0095 (OLS R^2 = 0.01136).
- **Interpretation:** Short-horizon return direction has low signal-to-noise ratio in NEPSE. Even gradient-boosted models yield only modest lift over naive baselines, reinforcing that historical price/volume patterns alone cannot guarantee directional trading profits.
- **Limitations:** Overlapping 5-session targets, transaction costs, bid-ask spreads, and macroeconomic shocks are not modeled.

## F6: Substantially Higher Predictability of Near-Term Volatility (Experiment B)
- **Research Question:** Can ML models forecast 5-session realized volatility better than a historical baseline?
- **Evidence:** On the untouched test set (2023-08-30 to 2025-09-03, N=44,237), XGBoost achieved MAE = 0.00884, RMSE = 0.01223, R^2 = 0.2413, compared to the 20-day Historical Volatility Baseline (MAE = 0.01009, RMSE = 0.01423, R^2 = -0.0257). Top SHAP drivers: rolling_vol_20d, atr_14_pct, relative_volume_20d (volatility features account for 47.6% of total |SHAP|).
- **Statistical Result:** Test RMSE change vs. baseline: -0.001991.
- **Interpretation:** Consistent with strong volatility clustering (H3), near-term realized volatility is far more forecastable than return direction, with historical volatility and range features dominating SHAP attribution.
- **Limitations:** Sudden regime shifts or corporate-action price jumps create unforecastable volatility spikes.

