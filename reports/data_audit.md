# NEPSE Dataset Audit Report

**Generated (UTC):** 2026-12-15T00:49:04.480248+00:00

## 1. Dataset Summary
- **CSV Files:** 100
- **Unique Companies:** 100
- **Total Rows:** 201,115
- **Columns:** 24
- **Date Range:** 2012-01-01 to 2025-09-21
- **Unique Trading Sessions:** 3,140
- **Median Trading Sessions per Full Year:** 231
- **Precomputed Technical Indicators Present:** True
- **Corporate Action Assessment:** Prices appear unadjusted for at least some corporate actions (bonus/right shares), evidenced by 278 single-day drops exceeding -15% despite NEPSE's +/-10% circuit limit.

## 2. Data Quality Warnings
- Detected 15,715 OHLC relationship violations (e.g., high < open: 8,034, low > open: 7,586).
- Detected non-positive prices (open<=0: 20, close<=0: 1).
- Precomputed raw_rsi_14 is non-null on the VERY FIRST trading day for 100 companies, indicating backward-fill or non-causal calculation. Raw indicator columns MUST NOT be trusted for ML; all technical indicators will be recomputed strictly causally from OHLCV.
- Detected 288 daily returns exceeding +/-15% (positive: 10, negative: 278). Because NEPSE has a +/-10% daily circuit limit, large negative jumps strongly indicate unadjusted corporate actions (bonus shares, right shares, cash dividends) rather than pure market moves.
- Heterogeneous company coverage: observations per stock range from 37 to 3136.

## 3. OHLC, Price & Volume Validation
- Zero/Negative Open: 20
- Zero/Negative High: 10
- Zero/Negative Low: 10
- Zero/Negative Close: 1
- Zero Volume Sessions: 0
- Negative Volume Sessions: 0
- Any OHLC Relationship Violation: 15,715 (high < low: 0, high < open: 8,034, high < close: 36, low > open: 7,586, low > close: 60)

## 4. Duplicate Report
- Exact Duplicate Rows: 0
- Duplicate (Symbol, Date) Rows: 0

## 5. Extreme Returns (> +/-15%)
- Total Extreme Returns: 288 (Positive: 10, Negative: 278)

## 6. Company Coverage
- Min / Median / Max Observations per Stock: 37 / 2202.5 / 3136
- Companies with >= 250 sessions: 99
- Companies with >= 1,000 sessions: 80

## 7. Missing Value Summary
| Column | Missing Count | Missing % |
| --- | ---: | ---: |
| `symbol` | 0 | 0.00% |
| `date` | 0 | 0.00% |
| `open` | 0 | 0.00% |
| `high` | 0 | 0.00% |
| `low` | 0 | 0.00% |
| `close` | 0 | 0.00% |
| `percent_change_raw` | 0 | 0.00% |
| `volume` | 4 | 0.00% |
| `turnover` | 0 | 0.00% |
| `raw_daily_return` | 100 | 0.05% |
| `raw_log_return` | 100 | 0.05% |
| `raw_sma_5` | 400 | 0.20% |
| `raw_sma_20` | 1,900 | 0.94% |
| `raw_ema_12` | 0 | 0.00% |
| `raw_ema_26` | 0 | 0.00% |
| `raw_rsi_14` | 1,300 | 0.65% |
| `raw_macd` | 0 | 0.00% |
| `raw_macd_signal` | 0 | 0.00% |
| `raw_atr_14` | 1,300 | 0.65% |
| `raw_bb_middle` | 1,900 | 0.94% |
| `raw_bb_std` | 1,900 | 0.94% |
| `raw_bb_upper` | 1,900 | 0.94% |
| `raw_bb_lower` | 1,900 | 0.94% |
| `raw_obv` | 0 | 0.00% |
