"""Page 2: Stock Explorer."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from dashboard.utils import (
    ACCENT_AMBER,
    ACCENT_BLUE,
    NEG_RED,
    POS_GREEN,
    inject_terminal_css,
    load_features_panel,
    style_plotly_figure,
)

st.set_page_config(page_title="Stock Explorer | NEPSE Intelligence", layout="wide")
inject_terminal_css()

st.title("Stock Explorer")

try:
    df = load_features_panel()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

symbols = sorted(df["symbol"].unique())
default_idx = symbols.index("NABIL") if "NABIL" in symbols else 0

col_sel1, col_sel2, col_sel3 = st.columns([1.2, 1.8, 2.0])
with col_sel1:
    sym = st.selectbox("Primary Company", symbols, index=default_idx)
sdf = df[df["symbol"] == sym].sort_values("date")
min_d, max_d = sdf["date"].min().date(), sdf["date"].max().date()

with col_sel2:
    date_range = st.date_input("Date Range", value=(min_d, max_d), min_value=min_d, max_value=max_d)
with col_sel3:
    overlays = st.multiselect(
        "Price Overlays (Strictly Causal)",
        ["SMA 5", "SMA 20", "SMA 50", "Bollinger Bands"],
        default=["SMA 20", "Bollinger Bands"],
    )

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    sdf = sdf[(sdf["date"] >= start_d) & (sdf["date"] <= end_d)]

# KPI Row
if not sdf.empty:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Sessions in Range", f"{len(sdf):,}")
    k2.metric("Last Close (NPR)", f"{sdf['close'].iloc[-1]:,.2f}")
    period_ret = (sdf["close"].iloc[-1] / sdf["close"].iloc[0] - 1.0) * 100.0
    k3.metric("Period Return (%)", f"{period_ret:+.2f}%")
    k4.metric("Daily Volatility (%)", f"{sdf['daily_return'].std() * 100.0:.2f}%")

# Candlestick + Volume Subplot
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.06,
    row_heights=[0.74, 0.26],
)
fig.add_trace(
    go.Candlestick(
        x=sdf["date"],
        open=sdf["open"],
        high=sdf["high"],
        low=sdf["low"],
        close=sdf["close"],
        name=f"{sym} OHLC",
        increasing_line_color=POS_GREEN,
        decreasing_line_color=NEG_RED,
    ),
    row=1,
    col=1,
)

if "SMA 5" in overlays and "sma_5" in sdf.columns:
    fig.add_trace(go.Scatter(x=sdf["date"], y=sdf["sma_5"], name="SMA 5", line=dict(color="#a78bfa", width=1.2)), row=1, col=1)
if "SMA 20" in overlays and "sma_20" in sdf.columns:
    fig.add_trace(go.Scatter(x=sdf["date"], y=sdf["sma_20"], name="SMA 20", line=dict(color=ACCENT_BLUE, width=1.4)), row=1, col=1)
if "SMA 50" in overlays and "sma_50" in sdf.columns:
    fig.add_trace(go.Scatter(x=sdf["date"], y=sdf["sma_50"], name="SMA 50", line=dict(color=ACCENT_AMBER, width=1.4)), row=1, col=1)
if "Bollinger Bands" in overlays and "bb_upper" in sdf.columns:
    fig.add_trace(go.Scatter(x=sdf["date"], y=sdf["bb_upper"], name="BB Upper", line=dict(color="#64748b", width=1, dash="dot")), row=1, col=1)
    fig.add_trace(go.Scatter(x=sdf["date"], y=sdf["bb_lower"], name="BB Lower", line=dict(color="#64748b", width=1, dash="dot")), row=1, col=1)

fig.add_trace(
    go.Bar(x=sdf["date"], y=sdf["volume"], name="Volume", marker_color=ACCENT_BLUE, opacity=0.65),
    row=2,
    col=1,
)
style_plotly_figure(fig, f"{sym} OHLC Price & Trading Volume", "Date", "Price (NPR)", height=540)
fig.update_layout(xaxis_rangeslider_visible=False)
fig.update_yaxes(title_text="Volume (Shares)", row=2, col=1)
st.plotly_chart(fig, use_container_width=True)

# Technical Oscillators: RSI & MACD
c1, c2 = st.columns(2)
with c1:
    fig_rsi = go.Figure()
    fig_rsi.add_trace(go.Scatter(x=sdf["date"], y=sdf["rsi_14"], mode="lines", name="RSI (14)", line=dict(color=ACCENT_BLUE, width=1.5)))
    fig_rsi.add_hline(y=70, line_dash="dash", line_color=NEG_RED)
    fig_rsi.add_hline(y=30, line_dash="dash", line_color=POS_GREEN)
    style_plotly_figure(fig_rsi, f"{sym} Causal Wilder RSI (14)", "Date", "RSI (0-100)", height=320)
    st.plotly_chart(fig_rsi, use_container_width=True)

with c2:
    fig_macd = go.Figure()
    fig_macd.add_trace(go.Scatter(x=sdf["date"], y=sdf["macd"], name="MACD (12,26)", line=dict(color=ACCENT_BLUE, width=1.5)))
    fig_macd.add_trace(go.Scatter(x=sdf["date"], y=sdf["macd_signal"], name="Signal (9)", line=dict(color=ACCENT_AMBER, width=1.3)))
    fig_macd.add_trace(go.Bar(x=sdf["date"], y=sdf["macd_hist"], name="Histogram", marker_color="#475569", opacity=0.7))
    style_plotly_figure(fig_macd, f"{sym} MACD (12, 26, 9)", "Date", "MACD (NPR)", height=320)
    st.plotly_chart(fig_macd, use_container_width=True)

# Multi-Stock Normalized Return Comparison
st.markdown("---")
st.subheader("Multi-Stock Normalized Performance Comparison (Base = 100)")
default_compare = [s for s in ["NABIL", "EBL", "SCB", "NLIC"] if s in symbols][:4]
compare_syms = st.multiselect("Compare Companies", symbols, default=default_compare)
if compare_syms:
    comp_df = df[df["symbol"].isin(compare_syms)].copy()
    if isinstance(date_range, tuple) and len(date_range) == 2:
        comp_df = comp_df[(comp_df["date"] >= pd.Timestamp(date_range[0])) & (comp_df["date"] <= pd.Timestamp(date_range[1]))]
    fig_cmp = go.Figure()
    for s_name, grp in comp_df.sort_values("date").groupby("symbol"):
        if grp.empty:
            continue
        norm = 100.0 * grp["close"] / grp["close"].iloc[0]
        fig_cmp.add_trace(go.Scatter(x=grp["date"], y=norm, mode="lines", name=s_name))
    style_plotly_figure(fig_cmp, "Normalized Closing Price Comparison (Start of Range = 100)", "Date", "Indexed Price (Base = 100)", height=400)
    st.plotly_chart(fig_cmp, use_container_width=True)
    st.caption("Interpretation: Rebasing to 100 enables apples-to-apples performance comparison across stocks with different nominal share prices.")
