"""Page 1: Market Overview."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.utils import (
    ACCENT_BLUE,
    NEG_RED,
    POS_GREEN,
    inject_terminal_css,
    load_clean_panel,
    load_json_report,
    style_plotly_figure,
)
from src.analysis.returns import compute_equal_weighted_proxy

st.set_page_config(page_title="Market Overview | NEPSE Intelligence", layout="wide")
inject_terminal_css()

st.title("Market Overview")

try:
    audit = load_json_report("data_audit.json")
    eda = load_json_report("eda_summary.json")
    df = load_clean_panel()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

s = audit["dataset_summary"]
st.markdown(
    f'<div class="disclaimer-banner">Historical dataset coverage: <strong>{s["earliest_date"]}</strong> to '
    f'<strong>{s["latest_date"]}</strong> (last available historical date). Market aggregate is a '
    f'<strong>Custom Equal-Weighted Proxy</strong> of daily stock returns (base = 100), not the official NEPSE index.</div>',
    unsafe_allow_html=True,
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Companies", f"{s['num_companies']}")
c2.metric("Trading Sessions", f"{s['unique_trading_sessions']:,}")
c3.metric("Median Sessions / Year", f"{s['median_sessions_per_full_year']}")
c4.metric("Last Historical Date", s["latest_date"])

# Custom Equal-Weighted Proxy Time Series + Volume
proxy = compute_equal_weighted_proxy(df)

col_left, col_right = st.columns([2, 1])
with col_left:
    fig_proxy = go.Figure()
    fig_proxy.add_trace(
        go.Scatter(
            x=proxy["date"],
            y=proxy["ew_proxy_index"],
            mode="lines",
            name="Equal-Weighted Proxy (Base=100)",
            line=dict(color=ACCENT_BLUE, width=1.8),
        )
    )
    style_plotly_figure(
        fig_proxy,
        title="Custom Equal-Weighted NEPSE Market Proxy (Base = 100)",
        xaxis_title="Date",
        yaxis_title="Index Level (Base = 100)",
    )
    st.plotly_chart(fig_proxy, use_container_width=True)
    st.caption(
        "Interpretation: Tracks compounded mean daily returns across active stocks in the dataset. "
        "Distinct from official market-cap weighted NEPSE index."
    )

with col_right:
    ret_vals = proxy["ew_proxy_return"].dropna() * 100.0
    fig_hist = go.Figure(
        data=[
            go.Histogram(
                x=ret_vals,
                nbinsx=60,
                marker_color=ACCENT_BLUE,
                opacity=0.82,
                name="Daily Proxy Return (%)",
            )
        ]
    )
    style_plotly_figure(
        fig_hist,
        title="Daily Equal-Weighted Proxy Return Distribution (%)",
        xaxis_title="Daily Return (%)",
        yaxis_title="Trading Sessions (Count)",
    )
    st.plotly_chart(fig_hist, use_container_width=True)
    st.caption("Interpretation: Heavy-tailed distribution with sharp peak around 0% and pronounced tail events.")

# Aggregate Volume & Selected Stock Preview
st.markdown("---")
st.subheader("Selected Stock Price & Aggregate Volume")
symbols = sorted(df["symbol"].unique())
default_idx = symbols.index("NABIL") if "NABIL" in symbols else 0
selected_sym = st.selectbox("Select Stock for Quick Inspection", symbols, index=default_idx)
sdf = df[df["symbol"] == selected_sym].sort_values("date")

c_a, c_b = st.columns(2)
with c_a:
    fig_p = go.Figure(
        go.Scatter(x=sdf["date"], y=sdf["close"], mode="lines", name=f"{selected_sym} Close", line=dict(color=POS_GREEN, width=1.6))
    )
    style_plotly_figure(fig_p, f"{selected_sym} Historical Closing Price (NPR)", "Date", "Close Price (NPR)", height=380)
    st.plotly_chart(fig_p, use_container_width=True)

with c_b:
    fig_v = go.Figure(
        go.Bar(x=sdf["date"], y=sdf["volume"], name=f"{selected_sym} Volume", marker_color=ACCENT_BLUE, opacity=0.75)
    )
    style_plotly_figure(fig_v, f"{selected_sym} Daily Trading Volume (Shares)", "Date", "Volume (Shares)", height=380)
    st.plotly_chart(fig_v, use_container_width=True)

# Top & Bottom Historical Performers + Annual Summary
st.markdown("---")
st.subheader("Historical Stock Performance & Annual Proxy Summary")
t1, t2 = st.columns(2)
with t1:
    st.markdown("**Top 10 Cumulative Return Stocks (Unadjusted Close)**")
    top10 = pd.DataFrame(eda["returns"]["top_10_cumulative_return"])[
        ["symbol", "sessions", "cumulative_return", "std_daily_return", "positive_pct"]
    ].copy()
    top10["cumulative_return"] = (top10["cumulative_return"] * 100).round(2)
    top10["std_daily_return"] = (top10["std_daily_return"] * 100).round(2)
    top10.columns = ["Symbol", "Sessions", "Cum. Return (%)", "Daily Vol (%)", "Pos Days (%)"]
    st.dataframe(top10, use_container_width=True, hide_index=True)

with t2:
    st.markdown("**Bottom 10 Cumulative Return Stocks (Unadjusted Close)**")
    bot10 = pd.DataFrame(eda["returns"]["bottom_10_cumulative_return"])[
        ["symbol", "sessions", "cumulative_return", "std_daily_return", "positive_pct"]
    ].copy()
    bot10["cumulative_return"] = (bot10["cumulative_return"] * 100).round(2)
    bot10["std_daily_return"] = (bot10["std_daily_return"] * 100).round(2)
    bot10.columns = ["Symbol", "Sessions", "Cum. Return (%)", "Daily Vol (%)", "Pos Days (%)"]
    st.dataframe(bot10, use_container_width=True, hide_index=True)

ann_df = pd.DataFrame(eda["returns"]["annual_proxy_summary"])
ann_df["compounded_return_pct"] = ann_df["compounded_return"] * 100.0
ann_df["color"] = ann_df["compounded_return_pct"].apply(lambda x: POS_GREEN if x >= 0 else NEG_RED)
fig_ann = go.Figure(
    go.Bar(
        x=ann_df["year"].astype(str),
        y=ann_df["compounded_return_pct"],
        marker_color=ann_df["color"],
        name="Annual Proxy Return (%)",
    )
)
style_plotly_figure(fig_ann, "Annual Equal-Weighted Proxy Compounded Return (%)", "Year", "Return (%)", height=360)
st.plotly_chart(fig_ann, use_container_width=True)
