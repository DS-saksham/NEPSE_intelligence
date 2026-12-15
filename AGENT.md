# AGENT.md — NEPSE Intelligence

## 1. Project Identity

**Project Name:** NEPSE Intelligence

**Project Type:** Data Science, Exploratory Data Analysis, Statistical Research, Machine Learning, and Interactive Analytics.

**Primary Dataset:**
https://www.kaggle.com/datasets/rohankasichhwa/nepse-daily-stock-data-2012-2025

**Project Objective:**

Build a comprehensive, research-oriented analytical platform that investigates the behaviour of Nepal's stock market using historical stock data, statistical analysis, feature engineering, and machine learning.

This project must demonstrate a strong understanding of the complete data science lifecycle:

- Data acquisition and understanding.
- Data cleaning and preprocessing.
- Exploratory data analysis.
- Statistical investigation and hypothesis testing.
- Feature engineering.
- Machine learning experimentation.
- Model evaluation and explainability.
- Interactive data visualization.
- Reproducible research.

This is an educational and research platform, NOT a financial advisory or guaranteed stock prediction system.

---

# 2. Core Development Philosophy

Do not build this as a collection of disconnected charts and machine learning models.

Every analytical component must answer a meaningful research question.

Prioritize:

1. Statistical correctness over visual complexity.
2. Data quality over model complexity.
3. Interpretability over black-box predictions.
4. Reproducibility over one-time notebook execution.
5. Honest evaluation over impressive-looking accuracy.
6. Meaningful financial insights over generic visualizations.

Never fabricate results, statistics, model performance, company information, or dataset characteristics.

Do not assume a column exists until the actual dataset has been inspected.

---

# 3. Dataset and Data Audit

Use the Kaggle dataset specified above.

The first development task is to inspect the downloaded dataset.

Determine:

- Number of CSV files.
- Number of companies.
- Available columns.
- Data types.
- Earliest and latest available dates.
- Number of observations per company.
- Missing values.
- Duplicate records.
- Duplicate dates within individual stocks.
- Invalid prices and volumes.
- Inconsistent ticker symbols.
- Whether technical indicators are already included.
- Whether prices are adjusted for corporate actions.
- Whether different companies have different historical coverage.

Create a data audit report.

Generate:

- Dataset summary.
- Missing-value report.
- Duplicate report.
- Data-type report.
- Company coverage report.
- Date coverage report.
- Data quality warnings.

Store raw data separately from processed data.

Never overwrite the original dataset.

If the dataset contains multiple files, create a standardized combined dataset while preserving the original company identifier.

### Data quality requirements

- Validate OHLC relationships.
- Check for zero or negative prices.
- Investigate extreme returns.
- Check missing trading sessions without automatically assuming every calendar day should have a record.
- Sort observations chronologically within each company.
- Handle missing data without introducing future information.
- Document every preprocessing decision.

Do not silently delete unusual observations. Investigate them first.

---

# 4. Research Module I — Exploratory Data Analysis

The EDA module must investigate the underlying behaviour of NEPSE.

## 4.1 Market Overview

Research questions:

- How has the market evolved over the available historical period?
- Which stocks have the highest historical returns?
- Which stocks have the highest volatility?
- How does trading activity change over time?
- Are there periods of simultaneous gains or losses across stocks?
- How do individual stock movements compare with the broader market?

Visualizations:

- Closing-price time series.
- Trading-volume time series.
- Daily return distributions.
- Monthly and annual return summaries.
- Top and bottom performing stocks.
- Stock performance comparisons.
- Annual volatility comparisons.

Clearly distinguish individual stock performance from market-wide performance.

Do not construct a market index by simply averaging stock prices.

If an appropriate official index dataset is unavailable, label any calculated aggregate as a custom equal-weighted proxy.

## 4.2 Return Analysis

Calculate:

Daily simple return:

R_t = (P_t / P_(t-1)) - 1

Daily logarithmic return:

r_t = ln(P_t / P_(t-1))

Investigate:

- Return distribution.
- Mean and median returns.
- Standard deviation.
- Skewness.
- Kurtosis.
- Positive versus negative return frequency.
- Consecutive positive and negative sessions.
- Extreme return observations.
- Monthly and annual return patterns.

Compare simple and logarithmic returns.

Explain why financial returns are generally more useful than raw price comparisons for studying performance.

## 4.3 Volatility Analysis

Calculate rolling volatility using:

- 5 trading sessions.
- 20 trading sessions.
- 60 trading sessions.

Investigate:

- Volatility clustering.
- Periods of elevated volatility.
- Volatility persistence.
- Relationship between volume and volatility.
- Cross-company volatility differences.

Use rolling standard deviation of returns.

Annualize volatility only when the assumption and scaling convention are documented.

Investigate volatility clustering using:

- Return plots.
- Squared return autocorrelation.
- ARCH-LM test.

Consider GARCH as an optional advanced extension if the dataset and statistical assumptions support it.

## 4.4 Correlation and Diversification

Investigate:

- Correlations between individual stocks.
- Whether stocks in similar sectors move together, if sector metadata is available.
- Highly correlated stock pairs.
- Correlation stability across different time periods.
- Correlation during extreme market movements.

Implement:

- Pearson correlation.
- Spearman correlation.
- Correlation heatmaps.
- Rolling correlation.
- Hierarchical clustering.

Use clustering to identify groups of stocks with similar historical return behaviour.

Explore whether combining less-correlated stocks reduces historical portfolio volatility.

Clearly explain that historical diversification does not guarantee future risk reduction.

## 4.5 Technical Indicator Research

Investigate available technical indicators, including:

- RSI.
- MACD.
- SMA.
- EMA.
- ATR.
- Bollinger Bands.
- OBV.

Research questions:

- Does RSI contain information about future returns?
- Do moving-average crossovers contain predictive information?
- Does trading volume provide information beyond historical prices?
- Are Bollinger Band breakouts associated with increased future volatility?
- Does OBV add useful predictive information?

Do not assume that traditional technical analysis claims are true.

Test them empirically.

Check indicator calculations and avoid using indicators that contain future information.

---

# 5. Research Module II — Statistical Analysis

Create a dedicated Statistical Research Lab.

Every hypothesis must include:

- Research question.
- Null hypothesis (H0).
- Alternative hypothesis (H1).
- Statistical method.
- Assumptions.
- Test statistic.
- P-value.
- Interpretation.
- Limitations.

Suggested investigations:

### Hypothesis 1: Trading volume and volatility

H0: Trading volume and absolute returns have no statistically significant association.

H1: Trading volume and absolute returns have a statistically significant association.

Methods:

- Pearson correlation.
- Spearman correlation.
- Regression analysis.

### Hypothesis 2: Return distribution

Investigate whether stock returns are normally distributed.

Methods:

- Histogram.
- Q-Q plot.
- Shapiro-Wilk test on appropriately sized samples.
- Jarque-Bera test.

Explain heavy tails, skewness, and the limitations of normality assumptions.

### Hypothesis 3: Volatility clustering

Investigate whether large return movements tend to be followed by large movements.

Methods:

- Autocorrelation of returns.
- Autocorrelation of squared returns.
- ARCH-LM test.

### Hypothesis 4: Momentum persistence

Investigate whether recent historical returns contain information about subsequent returns.

Methods:

- Lagged-return analysis.
- Rank correlation.
- Regression.
- Out-of-sample evaluation.

### Hypothesis 5: Market regime differences

Investigate whether return and volatility characteristics differ between historically identified market regimes.

Use a clearly documented regime definition.

Avoid choosing regimes based on future information.

### Statistical integrity

- Correct for multiple hypothesis testing when performing many comparisons.
- Report effect sizes, not just p-values.
- Do not interpret correlation as causation.
- Report sample sizes.
- Document assumptions and limitations.
- Distinguish statistical significance from practical significance.

---

# 6. Research Module III — Feature Engineering

Build a reusable feature-engineering pipeline.

Features may include:

## Price Features

- Daily returns.
- Log returns.
- High-low percentage range.
- Open-close percentage change.
- Lagged returns.
- Price momentum.

## Rolling Features

- 5-session rolling return.
- 10-session rolling return.
- 20-session rolling return.
- 20-session rolling volatility.
- 60-session rolling volatility.
- Rolling average volume.

## Technical Features

- RSI.
- MACD.
- MACD signal.
- SMA ratios.
- EMA ratios.
- Bollinger Band width.
- ATR.
- OBV.

## Volume Features

- Volume percentage change.
- Rolling average volume.
- Volume relative to rolling average.
- Price-volume interaction.

Use only features that are available at the prediction timestamp.

Fit scalers, imputers, and feature transformations using training data only.

Never allow future information into historical features.

Create a feature dictionary documenting:

- Feature name.
- Definition.
- Calculation.
- Data dependencies.
- Availability timestamp.
- Potential leakage risks.

---

# 7. Research Module IV — Machine Learning

Build two primary machine learning experiments.

## Experiment A: Five-Session Return Direction Classification

Research question:

Can historical OHLCV data and technical indicators help classify the direction of a stock's return over the next five trading sessions?

Target:

R_(t,t+5) = (Close_(t+5) - Close_t) / Close_t

Define:

- Class 1: Positive future return.
- Class 0: Zero or negative future return.

Investigate the implications of overlapping five-session targets.

Potential models:

1. Majority-class baseline.
2. Logistic Regression.
3. Random Forest Classifier.
4. XGBoost Classifier.
5. LightGBM Classifier.

Do not assume that complex models are better.

Evaluate:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.
- PR-AUC.
- Confusion matrix.
- Calibration.

Compare all models against a simple baseline.

Investigate performance by stock and across different time periods.

## Experiment B: Five-Session Volatility Forecasting

Research question:

Can historical stock characteristics help forecast realized volatility over the next five trading sessions?

Define the target using future five-session realized volatility:

Future volatility = standard deviation of the next five daily returns.

Potential models:

1. Historical volatility baseline.
2. Linear Regression.
3. Random Forest Regressor.
4. XGBoost Regressor.
5. LightGBM Regressor.

Evaluate:

- MAE.
- RMSE.
- R-squared.

Compare ML models against the historical volatility baseline.

Investigate performance across different volatility regimes.

---

# 8. Model Validation and Leakage Prevention

This section is mandatory.

Financial time-series data must never be randomly divided into training and testing sets.

Use chronological splitting.

Initial experiment:

- Training: earliest 70%.
- Validation: following 15%.
- Testing: final 15%.

Use walk-forward validation for more robust evaluation.

Account for:

- Multiple companies.
- Different historical coverage.
- Five-session overlapping targets.
- Target horizon boundaries.
- Feature availability.
- Missing observations.

Ensure that training labels do not overlap into validation or testing periods when this would introduce leakage.

For a model intended to generalize to future dates for known stocks, use chronological splits across the relevant panel.

If investigating generalization to unseen companies, design a separate company-held-out experiment.

Never use future data for:

- Imputation.
- Scaling.
- Feature selection.
- Hyperparameter tuning.
- Threshold optimization.
- Feature importance analysis.

Keep the final test set untouched until the modelling decisions are finalized.

---

# 9. Research Module V — Explainable AI

Use SHAP to investigate model behaviour.

Required analyses:

- Global feature importance.
- SHAP summary plot.
- Feature dependence plots.
- Individual prediction explanations.
- Feature importance comparisons across models.

Investigate:

- Which features contribute most to model predictions?
- Does trading volume contribute meaningful predictive information?
- Does historical volatility dominate predictions?
- Do feature contributions change across market regimes?
- Are models relying on redundant technical indicators?

Explain the difference between predictive contribution and causal influence.

Do not claim that SHAP proves why a stock price moved.

---

# 10. Interactive Web Application

Build an interactive analytical platform.

Recommended stack:

- Python.
- Pandas.
- NumPy.
- SciPy.
- Statsmodels.
- Scikit-learn.
- XGBoost.
- LightGBM.
- SHAP.
- Plotly.
- Streamlit.

The dashboard should have the following pages.

## Page 1: Market Overview

Display:

- Dataset coverage.
- Number of companies.
- Available trading sessions.
- Overall market data coverage.
- Selected stock price chart.
- Volume chart.
- Return distribution.
- Historical performance summaries.

Never invent live market prices.

Clearly label the historical data's last available date.

## Page 2: Stock Explorer

Allow users to:

- Select a company.
- Select a date range.
- View OHLC charts.
- Inspect trading volume.
- Explore returns.
- View technical indicators.
- Compare multiple stocks.

## Page 3: Statistical Research Lab

Display:

- Return distributions.
- Volatility analysis.
- Correlation matrix.
- Rolling correlation.
- Statistical test results.
- Hypothesis interpretations.
- Market regime analysis.

## Page 4: Machine Learning Lab

Display:

- Available experiments.
- Model comparison.
- Evaluation metrics.
- Confusion matrices.
- Prediction versus actual results.
- Walk-forward performance.
- Per-company evaluation.

Make it clear that predictions are experimental estimates, not guaranteed outcomes.

## Page 5: Explainable AI

Display:

- SHAP global importance.
- Feature dependence.
- Individual prediction explanations.
- Model comparison.
- Model limitations.

## Page 6: Research Findings

Present the most important findings from the analysis.

Every finding must be generated from actual computed results.

Include:

- Research question.
- Evidence.
- Statistical results where relevant.
- Interpretation.
- Limitations.

Do not hardcode research conclusions.

---

# 11. Project Architecture

Use the following structure:

nepse-intelligence/

    AGENT.md
    README.md
    requirements.txt
    .gitignore

    data/
        raw/
        interim/
        processed/

    notebooks/
        01_data_audit.ipynb
        02_data_cleaning.ipynb
        03_market_eda.ipynb
        04_return_analysis.ipynb
        05_volatility_analysis.ipynb
        06_correlation_analysis.ipynb
        07_statistical_testing.ipynb
        08_feature_engineering.ipynb
        09_return_classification.ipynb
        10_volatility_forecasting.ipynb
        11_model_explainability.ipynb

    src/
        data/
            load_data.py
            validate_data.py
            preprocess.py

        features/
            technical_indicators.py
            price_features.py
            volume_features.py
            feature_pipeline.py

        analysis/
            returns.py
            volatility.py
            correlation.py
            hypothesis_testing.py
            market_regimes.py

        models/
            classification.py
            regression.py
            validation.py
            evaluation.py

        explainability/
            shap_analysis.py

        utils/
            config.py
            logging.py

    dashboard/
        app.py
        pages/

    models/
    reports/
    tests/

Do not put all project logic inside one Python file or one notebook.

Keep notebooks focused on exploration and interpretation.

Move reusable logic into src/.

---

# 12. Engineering Standards

Follow these standards:

- Use meaningful variable names.
- Write modular and reusable functions.
- Add docstrings to important functions.
- Use type hints where practical.
- Handle exceptions properly.
- Avoid unnecessary global variables.
- Use configuration files for important settings.
- Fix random seeds where reproducibility is required.
- Log preprocessing and training steps.
- Save model configurations and evaluation metrics.
- Add unit tests for data processing and feature engineering.
- Ensure no target leakage.
- Make the dashboard responsive and readable.
- Avoid hardcoded dataset assumptions.

Use a requirements.txt file with compatible package versions.

The application must provide useful error messages when data files are missing or invalid.

---

# 13. Design Direction

Create a professional quantitative research interface.

Visual direction:

- Dark navy and charcoal backgrounds.
- Restrained green and red for positive and negative market movements.
- Clear typography.
- Minimal visual clutter.
- Consistent spacing.
- Professional charts.
- Responsive layouts.
- Interactive Plotly visualizations.

The design should resemble a quantitative research terminal rather than a generic template dashboard.

Prioritize readability and analytical clarity.

Avoid excessive gradients, unnecessary animations, and decorative components.

Every chart must have:

- Descriptive title.
- Axis labels.
- Units.
- Legend where needed.
- Appropriate date formatting.
- Clear interpretation.

---

# 14. Testing and Research Reproducibility

Create tests for:

- OHLC validation.
- Return calculation.
- Rolling feature calculation.
- Missing-value handling.
- Chronological sorting.
- Target generation.
- Feature timestamp alignment.
- Train/test separation.
- Prediction evaluation.

Ensure that running the pipeline twice with the same data and configuration produces reproducible results where applicable.

Save:

- Dataset audit reports.
- Feature definitions.
- Model configurations.
- Validation results.
- Final metrics.
- Experiment timestamps.
- Research findings.

Do not commit large raw datasets or trained model files to GitHub unnecessarily.

---

# 15. Development Roadmap

Develop the project incrementally.

Phase 1: Dataset inspection and audit.

Phase 2: Cleaning and preprocessing.

Phase 3: Exploratory data analysis.

Phase 4: Statistical investigation.

Phase 5: Feature engineering.

Phase 6: Return direction classification.

Phase 7: Volatility forecasting.

Phase 8: Model explainability.

Phase 9: Dashboard development.

Phase 10: Testing, documentation, and final research report.

At the end of each phase:

1. Explain what was implemented.
2. List files created or modified.
3. Run relevant tests.
4. Report errors and unresolved issues.
5. Explain the analytical findings supported by actual results.
6. Identify the next development task.

Do not skip phases without justification.

Do not generate a dashboard using fabricated placeholder data.

Do not claim that a phase is complete unless its requirements have actually been implemented and tested.

---

# 16. Final Deliverables

The finished project must include:

1. A complete and reproducible data audit.
2. Documented exploratory data analysis.
3. Statistical research with hypothesis testing.
4. Reusable feature engineering pipeline.
5. Two properly evaluated ML experiments.
6. Walk-forward validation.
7. Model explainability analysis.
8. Interactive Streamlit research dashboard.
9. Comprehensive GitHub README.
10. Research findings report.
11. Automated tests.
12. Clear documentation of limitations.

The final objective is to demonstrate that the developer can independently investigate a real-world financial dataset, formulate research questions, perform rigorous analysis, build and evaluate predictive models, and communicate findings through a usable analytical product.

**The quality of the research and correctness of the methodology matter more than the number of algorithms implemented.**