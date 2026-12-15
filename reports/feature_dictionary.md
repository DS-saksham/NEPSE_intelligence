# NEPSE Intelligence — Feature Dictionary

Total model features: **31** (all strictly causal at `close_t`).

| Feature | Category | Calculation | Availability | Leakage Risk |
| --- | --- | --- | --- | --- |
| `daily_return` | Price | `(close_t / close_{t-1}) - 1` | `close_t` | Low; strictly uses t and t-1 within the same symbol. |
| `log_return` | Price | `ln(close_t / close_{t-1})` | `close_t` | Low; strictly causal. |
| `hl_pct_range` | Price | `(high_t - low_t) / close_t` | `close_t` | Low; uses session t OHLC only. |
| `oc_pct_change` | Price | `(close_t - open_t) / open_t` | `close_t` | Low; uses session t OHLC only (note NEPSE open-price quirks). |
| `ret_lag_{1,2,3,5,10}` | Price | `daily_return_{t-k}` | `close_{t-k}` | None; strictly lagged within symbol. |
| `rolling_ret_{5,10,20}d` | Rolling | `(close_t / close_{t-w}) - 1` | `close_t` | None; trailing window only. |
| `rolling_vol_{5,20,60}d` | Rolling | `std(daily_return_{t-w+1..t}, ddof=1)` | `close_t` | None; strictly backward-looking rolling window. |
| `vol_ratio_5_20` | Rolling | `rolling_vol_5d / rolling_vol_20d` | `close_t` | None; ratio of two causal rolling volatilities. |
| `rsi_14` | Technical | `100 - 100 / (1 + EWM_14(gain) / EWM_14(loss))` | `close_t` | None; replaces leaked raw_rsi_14 from source CSVs. |
| `macd / macd_signal / macd_hist` | Technical | `EMA_12(close) - EMA_26(close); signal = EMA_9(MACD)` | `close_t` | None; scale-dependent across stocks (tree models handle naturally; linear models scale on train fold). |
| `close_to_sma_20 / sma_5_to_20 / close_to_ema_12` | Technical | `(price_or_fast / slow_ma) - 1` | `close_t` | None; trailing averages only. |
| `atr_14_pct` | Technical | `EWM_14(TrueRange) / close_t` | `close_t` | None; causal Wilder EWM. |
| `bb_width / bb_pos` | Technical | `(BB_Upper - BB_Lower) / SMA_20; (close - BB_Lower) / (BB_Upper - BB_Lower)` | `close_t` | None; trailing 20-session window. |
| `obv_pct_change_5d` | Technical | `(OBV_t - OBV_{t-5}) / |OBV_{t-5}|` | `close_t` | None; strictly cumulative up to t. |
| `log_volume / volume_pct_change / relative_volume_20d / price_volume_interaction` | Volume | `ln(1+V_t); (V_t - V_{t-1})/V_{t-1}; V_t / mean(V_{t-19..t}); R_t * rel_vol_20d` | `close_t` | None; uses only current and past volume. |
