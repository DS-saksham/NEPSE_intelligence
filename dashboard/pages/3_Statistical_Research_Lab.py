"""Page 3: Statistical Research Lab."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats
import streamlit as st

from dashboard.utils import (
    ACCENT_AMBER,
    ACCENT_BLUE,
    NEG_RED,
    POS_GREEN,
    inject_terminal_css,
    load_clean_panel,
    load_json_report,
    style_plotly_figure,
)
from src.analysis.correlation import build_return_pivot, compute_rolling_pair_correlation
from src.analysis.market_regimes import assign_causal_market_regimes
from src.analysis.returns import compute_equal_weighted_proxy

st.set_page_config(page_title="Statistical Research Lab | NEPSE Intelligence", layout="wide")
inject_terminal_css()

st.title("Statistical Research Lab")

try:
    stats_report = load_json_report("statistical_tests.json")
    eda = load_json_report("eda_summary.json")
    df = load_clean_panel()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

st.markdown(
    f'<div class="disclaimer-banner">Multiple hypothesis testing correction applied: '
    f'<strong>{stats_report["multiple_testing_correction"]}</strong>. All tests report sample sizes, '
    f"effect sizes, assumptions, and limitations — statistical significance does not imply practical or causal significance.</div>",
    unsafe_allow_html=True,
)

# 1. Formal Hypothesis Summary Table
st.subheader("Formal Hypothesis Testing Summary (H1 – H5)")
h_rows = [
    {
        "ID": h["id"],
        "Hypothesis": h["title"],
        "N": f"{h['sample_size']:,}",
        "Statistic": f"{h['primary_test_statistic']:.4f} ({h['primary_test_statistic_name']})",
        "Raw p-value": f"{h['p_value']:.3e}",
        "FDR Adj. p-value": f"{h['fdr_adjusted_p_value']:.3e}",
        "Reject H0 (0.05)": "Yes" if h["reject_h0_fdr_05"] else "No",
    }
    for h in stats_report["hypotheses"]
]
st.dataframe(pd.DataFrame(h_rows), use_container_width=True, hide_index=True)

for h in stats_report["hypotheses"]:
    with st.expander(f"{h['id']}: {h['title']} — Detailed Methodology & Interpretation"):
        st.markdown(f"**Research Question:** {h['research_question']}")
        st.markdown(f"- **H0:** {h['h0']}")
        st.markdown(f"- **H1:** {h['h1']}")
        st.markdown(f"- **Method:** {h['method']}")
        st.markdown(f"- **Assumptions:** {h['assumptions']}")
        st.markdown(f"- **Effect Size:** `{h['effect_size']}`")
        st.markdown(f"- **Interpretation:** {h['interpretation']}")
        st.markdown(f"- **Limitations:** {h['limitations']}")

# 2. Q-Q Normality Plot & Volatility Clustering
st.markdown("---")
st.subheader("Return Normality (Q-Q Plot) & Rolling Volatility")
proxy = compute_equal_weighted_proxy(df)
r_proxy = proxy["ew_proxy_return"].dropna()

c1, c2 = st.columns(2)
with c1:
    osm, osr = stats.probplot(r_proxy.values, dist="norm", fit=False)
    slope, intercept = np.polyfit(osm, osr, 1)
    fig_qq = go.Figure()
    fig_qq.add_trace(go.Scatter(x=osm, y=osr * 100, mode="markers", name="Empirical Quantiles", marker=dict(color=ACCENT_BLUE, size=4, opacity=0.7)))
    fig_qq.add_trace(go.Scatter(x=osm, y=(slope * osm + intercept) * 100, mode="lines", name="Normal Reference", line=dict(color=NEG_RED, dash="dash")))
    style_plotly_figure(fig_qq, "Normal Q-Q Plot — Equal-Weighted Proxy Daily Returns", "Theoretical Normal Quantiles", "Empirical Daily Return (%)", height=380)
    st.plotly_chart(fig_qq, use_container_width=True)
    st.caption("Interpretation: Sharp S-curve deviations in both tails confirm heavy-tailed leptokurtic returns.")

with c2:
    fig_vol = go.Figure()
    for w, color in [(5, "#94a3b8"), (20, ACCENT_BLUE), (60, ACCENT_AMBER)]:
        rv = r_proxy.rolling(w, min_periods=w).std(ddof=1) * 100.0
        fig_vol.add_trace(go.Scatter(x=proxy["date"].iloc[rv.index], y=rv, mode="lines", name=f"{w}-Session Vol (%)", line=dict(color=color, width=1.4)))
    style_plotly_figure(fig_vol, "Rolling Daily Realized Volatility (5, 20, 60 Sessions)", "Date", "Daily Std Dev (%)", height=380)
    st.plotly_chart(fig_vol, use_container_width=True)
    st.caption("Interpretation: Pronounced volatility clustering across NEPSE bull/bear cycles.")

# 3. Correlation Heatmap & Rolling Pair Correlation
st.markdown("---")
st.subheader("Cross-Stock Correlation Matrix & Rolling Correlation")
corr_method = st.radio("Correlation Method", ["pearson", "spearman"], horizontal=True)
pivot = build_return_pivot(df, top_n_liquid=20)
corr_mat = pivot.corr(method=corr_method, min_periods=120)

fig_hm = go.Figure(
    data=go.Heatmap(
        z=corr_mat.values,
        x=corr_mat.columns,
        y=corr_mat.index,
        colorscale="RdBu",
        zmid=0,
        zmin=-1,
        zmax=1,
    )
)
style_plotly_figure(fig_hm, f"Top-20 Liquid NEPSE Stocks — {corr_method.title()} Return Correlation", "Stock", "Stock", height=520)
st.plotly_chart(fig_hm, use_container_width=True)

pair_cols = st.columns(2)
syms = list(pivot.columns)
with pair_cols[0]:
    sym_a = st.selectbox("Stock A (Rolling 60-Session Correlation)", syms, index=0)
with pair_cols[1]:
    sym_b = st.selectbox("Stock B (Rolling 60-Session Correlation)", syms, index=min(1, len(syms) - 1))

if sym_a != sym_b:
    rc_df = compute_rolling_pair_correlation(df, sym_a, sym_b, window=60)
    fig_rc = go.Figure(go.Scatter(x=rc_df["date"], y=rc_df["rolling_corr"], mode="lines", name=f"{sym_a} vs {sym_b}", line=dict(color=POS_GREEN, width=1.5)))
    fig_rc.add_hline(y=0, line_dash="dot", line_color="#64748b")
    style_plotly_figure(fig_rc, f"Rolling 60-Session Pearson Correlation: {sym_a} vs {sym_b}", "Date", "Correlation (r)", height=340)
    st.plotly_chart(fig_rc, use_container_width=True)

# 4. Causal Market Regime Analysis
st.markdown("---")
st.subheader("Causal Market Regime Analysis (Zero Future Leakage)")
regime_df = assign_causal_market_regimes(df)
reg_summary = pd.DataFrame(eda["regimes"])
reg_summary["mean_daily_return"] = (reg_summary["mean_daily_return"] * 100).round(3)
reg_summary["daily_volatility"] = (reg_summary["daily_volatility"] * 100).round(3)
st.dataframe(reg_summary, use_container_width=True, hide_index=True)

# 5. Empirical Technical Indicator Claims Table
st.markdown("---")
st.subheader("Empirical Validation of Technical Indicator Claims")
tech = stats_report["technical_indicator_empirical_tests"]
st.json(tech)
