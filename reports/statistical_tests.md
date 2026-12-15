# NEPSE Statistical Research Lab Report

**Generated (UTC):** 2026-12-15T00:57:26.900374+00:00
**Multiple Testing Correction:** Benjamini-Hochberg FDR (alpha = 0.05)

| ID | Hypothesis | N | Statistic | Raw p-value | FDR adj. p-value | Reject H0 (0.05) |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| H1 | Trading Volume and Volatility (Absolute Returns) | 201,010 | 0.0883 (Spearman rho) | 0.000e+00 | 0.000e+00 | Yes |
| H2 | Normality of Daily Market Returns | 3,139 | 1125.0808 (Jarque-Bera stat) | 4.918e-245 | 1.230e-244 | Yes |
| H3 | Volatility Clustering (Conditional Heteroskedasticity) | 3,139 | 475.6977 (ARCH-LM (5 lags)) | 1.403e-100 | 2.339e-100 | Yes |
| H4 | Short-Term Momentum Persistence (5-Session Horizon) | 59,995 | 0.0095 (OOS Spearman rho) | 1.984e-02 | 1.984e-02 | Yes |
| H5 | Return and Volatility Differences Across Causal Market Regimes | 2,961 | 73.7601 (Levene (Brown-Forsythe) F) | 5.289e-46 | 6.611e-46 | Yes |

## H1: Trading Volume and Volatility (Absolute Returns)
- **Research Question:** Is trading volume significantly associated with return magnitude (|R_t|) in NEPSE?
- **H0:** Log trading volume and absolute daily returns have no statistically significant association (rho = 0).
- **H1:** Log trading volume and absolute daily returns have a statistically significant association (rho != 0).
- **Method:** Pearson r, Spearman rank correlation rho, and HC3 robust OLS regression of |R_t| on log(1 + Volume).
- **Effect Size:** Spearman rho = 0.0883, Pearson r = 0.0776, OLS R^2 = 0.0060, slope = 0.000796
- **Interpretation:** Higher trading volume is positively associated with larger absolute returns (Spearman rho = 0.0883, OLS R^2 = 0.0060). Statistical significance is strong given the large sample, while the modest R^2 shows volume explains only a small fraction of single-day return magnitude.
- **Limitations:** Association is contemporaneous and does NOT imply causation; pooled panel p-values are inflated by cross-stock correlation.

## H2: Normality of Daily Market Returns
- **Research Question:** Are daily NEPSE equal-weighted proxy returns normally distributed?
- **H0:** Daily equal-weighted proxy returns follow a normal distribution (skewness = 0, excess kurtosis = 0).
- **H1:** Daily equal-weighted proxy returns deviate from normality.
- **Method:** Jarque-Bera test and Shapiro-Wilk test on the equal-weighted proxy return series.
- **Effect Size:** Skewness = 0.3475, Excess Kurtosis = 2.8559, Shapiro-Wilk W = 0.9538
- **Interpretation:** Normality is strongly rejected (JB = 1125.08, excess kurtosis = 2.86, Shapiro-Wilk W = 0.9538). NEPSE returns exhibit pronounced heavy tails (leptokurtosis), meaning extreme moves occur far more frequently than a Gaussian model predicts.
- **Limitations:** Large sample sizes make normality tests sensitive even to small deviations; however, the large excess kurtosis confirms practical non-normality.

## H3: Volatility Clustering (Conditional Heteroskedasticity)
- **Research Question:** Do large NEPSE return movements tend to be followed by large movements?
- **H0:** Squared daily returns have no autoregressive conditional heteroskedasticity (no ARCH effects up to lag 5).
- **H1:** Squared daily returns exhibit significant ARCH effects (volatility clustering).
- **Method:** Engle's ARCH-LM test (5 lags) and Ljung-Box Q-test on returns and squared returns.
- **Effect Size:** Squared-return ACF(1) = 0.3412, ACF(5) = 0.1808, Ljung-Box Q(5) on R^2 = 848.30
- **Interpretation:** Strong volatility clustering is detected (ARCH-LM = 475.70, squared-return ACF(1) = 0.3412). Turbulent sessions cluster together, supporting the predictability of near-term volatility in Experiment B.
- **Limitations:** ARCH-LM tests linear dependence in squared returns and can be influenced by structural regime shifts or extreme outliers.

## H4: Short-Term Momentum Persistence (5-Session Horizon)
- **Research Question:** Do trailing 5-session returns contain predictive information about subsequent 5-session returns?
- **H0:** Trailing 5-session returns have zero rank correlation with subsequent 5-session returns out-of-sample.
- **H1:** Trailing 5-session returns have a non-zero rank correlation with subsequent 5-session returns out-of-sample.
- **Method:** Spearman rank correlation and HC3 OLS evaluated on a chronological out-of-sample split (final 30% of dates).
- **Effect Size:** OOS Spearman rho = 0.0095 (In-sample rho = 0.0156), OOS OLS R^2 = 0.01136
- **Interpretation:** Out-of-sample rank correlation between trailing and forward 5-session returns is rho = 0.0095 (OLS R^2 = 0.01136). Even when statistically non-zero due to large N, the tiny R^2 indicates weak practical standalone predictability from simple 5-day momentum.
- **Limitations:** Overlapping 5-session targets inflate effective sample size and do not account for transaction costs or liquidity.

## H5: Return and Volatility Differences Across Causal Market Regimes
- **Research Question:** Do daily return magnitudes and variances differ across causally defined Bull/Bear x Low/High-Vol regimes?
- **H0:** Return dispersion (variance) and absolute return distributions are identical across all four causal market regimes.
- **H1:** At least one market regime differs significantly in return dispersion or absolute return distribution.
- **Method:** Brown-Forsythe (median-centered Levene) variance test and Kruskal-Wallis test across 4 strictly causal regimes.
- **Effect Size:** Levene F = 73.76, Kruskal-Wallis |R| H = 171.74 (epsilon^2 = 0.0580)
- **Interpretation:** Return dispersion differs substantially across causal regimes (Levene F = 73.76, Kruskal-Wallis epsilon^2 = 0.0580), confirming that NEPSE alternates between distinct low-volatility and high-volatility market states.
- **Limitations:** Regime labels depend on the 60-session lookback choice and exhibit serial persistence.

