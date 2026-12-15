# NEPSE Intelligence

A reproducible, research-oriented quantitative analytics platform investigating Nepal's stock market (**NEPSE**) using historical daily stock data (`2012-01-01` to `2025-09-21`), formal statistical hypothesis testing, strictly causal feature engineering, leakage-free machine learning, SHAP explainability, and an interactive dark-theme Streamlit research terminal.

> **Disclaimer:** This is an educational and quantitative research platform, **NOT** a financial advisory or guaranteed stock prediction system. All analytics and models are computed strictly from historical data (last available date: `2025-09-21`).

---

## Primary Dataset

- **Source:** [Kaggle — NEPSE Daily Stock Data (2012–2025)](https://www.kaggle.com/datasets/rohankasichhwa/nepse-daily-stock-data-2012-2025)
- **Coverage:** 100 companies (100 CSV files), 201,115 raw rows (201,114 clean rows), 3,140 unique trading sessions, median **231 trading sessions per full year**.
- **Audit Highlights:**
  - Detected **15,715 OHLC relationship violations** (largely NEPSE open-price recording conventions where `Open` reflects prior close while `High`/`Low` reflect intraday trades).
  - Detected **278 single-day drops exceeding -15%** despite NEPSE's ±10% daily circuit breaker, indicating unadjusted corporate actions (bonus/right shares).
  - Detected **non-causal Day-1 values in the source `RSI_14` column** for all 100 companies; all technical indicators are therefore recomputed strictly causally from cleaned OHLCV in `src/features/`.

---

## Key Computed Research Findings

All findings are generated dynamically from pipeline artifacts ([reports/research_findings.md](reports/research_findings.md)):

| Area | Computed Result |
| --- | --- |
| **Return Normality (H2)** | Strongly rejected — Equal-weighted proxy `Jarque-Bera = 1,125.08` (`FDR p = 1.23e-244`), excess kurtosis `2.86` (`Shapiro-Wilk W = 0.9538`); pooled stock excess kurtosis `106.94`. |
| **Volatility Clustering (H3)** | Strongly present — `ARCH-LM(5) = 475.70` (`FDR p = 2.34e-100`), squared-return `ACF(1) = 0.3412`; **76.8%** (76/99) of tested stocks exhibit significant ARCH effects (`p < 0.05`). |
| **Causal Market Regimes (H5)** | Significant dispersion differences across Bull/Bear × Low/High-Vol regimes (`Levene F = 73.76`, `FDR p = 6.61e-46`). |
| **Volume & Tail Correlation (H1, EDA)** | Log volume correlates with `|R_t|` (`Spearman rho = 0.0883`, `OLS R² = 0.0060`). Mean pairwise correlation across top-30 liquid stocks spikes from **`0.255` on normal days to `0.726` on extreme market days (`+0.471`)**. |
| **Experiment A: 5-Session Direction** | Untouched test set (`2023-08-30` to `2025-09-03`, `N=44,237`): Validation-selected `Random Forest` achieved `ROC-AUC = 0.5056`, `Accuracy = 53.22%` vs. `Majority Baseline` (`53.47%`, `ROC-AUC = 0.5000`), confirming low directional SNR. |
| **Experiment B: 5-Session Volatility** | Untouched test set (`N=44,237`): `XGBoost` achieved `MAE = 0.00884`, `RMSE = 0.01223`, `R² = 0.2413` vs. 20-day Historical Volatility Baseline (`MAE = 0.01009`, `RMSE = 0.01423`, `R² = -0.0257`). Top SHAP drivers: `rolling_vol_20d`, `atr_14_pct`, `relative_volume_20d`. |

---

## Project Architecture

```text
NEPSE_Intelligence/
├── README.md
├── requirements.txt
├── .streamlit/config.toml
├── data/
│   ├── raw/                # Original Kaggle CSVs (gitignored)
│   ├── interim/            # Combined raw snapshot (gitignored)
│   └── processed/          # Cleaned panel & feature matrix (gitignored)
├── notebooks/              # 11 focused exploration & interpretation notebooks (01–11)
├── src/
│   ├── data/               # download_data.py, load_data.py, validate_data.py, preprocess.py
│   ├── analysis/           # returns.py, volatility.py, correlation.py, market_regimes.py, hypothesis_testing.py
│   ├── features/           # price_features.py, volume_features.py, technical_indicators.py, feature_pipeline.py
│   ├── models/             # validation.py, evaluation.py, classification.py, regression.py
│   ├── explainability/     # shap_analysis.py
│   ├── utils/              # config.py, logging.py
│   └── run_pipeline.py     # Reproducible end-to-end runner
├── dashboard/
│   ├── app.py              # Quantitative research terminal home
│   ├── utils.py            # Cached loaders & dark Plotly theme
│   └── pages/              # 6 interactive analytical pages
├── models/                 # Serialized trained models (gitignored)
├── reports/                # Audit, EDA, stats, feature dict, ML metrics, SHAP, findings
└── tests/                  # Pytest suite for data, causal alignment, embargo splits, metrics
```

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Complete Reproducible Research Pipeline (Phases 1–8)
Downloads the Kaggle dataset (if not already present in `data/raw/`), runs the data audit, cleaning, EDA, statistical testing, causal feature engineering, Experiment A & B ML models with 5-session embargoed chronological and walk-forward validation, SHAP explainability, and generates all reports:
```bash
python -m src.run_pipeline
```

### 3. Launch the Interactive Quantitative Dashboard (Phase 9)
```bash
streamlit run dashboard/app.py
```
Once started, open `http://localhost:8501` in your browser to explore all 6 research modules.

### 4. Run Automated Tests
```bash
pytest -v tests/
```

---

## Methodological Integrity & Limitations

- **Zero Future Leakage:** Chronological 70/15/15 panel splits and 5-fold expanding walk-forward splits enforce a **5-session embargo** (`target_end_date < next_split_start_date`) so overlapping 5-session targets never bleed across train/validation/test boundaries. Imputers and scalers are fitted strictly on training folds.
- **Unadjusted Corporate Actions:** Without an official dividend/bonus-share adjustment ledger, extreme negative single-day price drops remain in raw prices (flagged transparently as `is_extreme_return`).
- **No Transaction Costs or Execution Modeling:** ML evaluations do not account for brokerage commissions, DP fees, capital gains tax, or liquidity slippage.
- **Predictive Contribution ≠ Causality:** SHAP values explain model predictions, not real-world economic causation.
