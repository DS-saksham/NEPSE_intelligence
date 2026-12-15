"""NEPSE Intelligence — Interactive Quantitative Research Terminal."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure repository root is on sys.path when launched via `streamlit run dashboard/app.py`
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from dashboard.utils import inject_terminal_css, load_json_report

st.set_page_config(
    page_title="NEPSE Intelligence | Quantitative Research Terminal",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_terminal_css()

st.title("NEPSE Intelligence — Quantitative Research Terminal")
st.markdown(
    '<div class="disclaimer-banner">'
    "<strong>Research & Educational Platform:</strong> All analytics, statistical tests, and machine learning "
    "experiments are computed strictly from historical NEPSE data. This platform is NOT financial advice and "
    "does NOT provide live market prices or guaranteed predictions."
    "</div>",
    unsafe_allow_html=True,
)

try:
    audit = load_json_report("data_audit.json")
    s = audit["dataset_summary"]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Companies Audited", f"{s['num_companies']}")
    col2.metric("Historical Trading Sessions", f"{s['unique_trading_sessions']:,}")
    col3.metric("Total Clean Observations", f"{s['total_rows'] - 1:,}")
    col4.metric("Last Available Historical Date", s["latest_date"])

    st.markdown("---")
    st.subheader("Research Modules")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            "**1. Market Overview**\n\n"
            "Dataset coverage, custom equal-weighted market proxy, return distributions, and top/bottom historical performers.\n\n"
            "**2. Stock Explorer**\n\n"
            "Interactive OHLC candlestick charts, volume, causal technical indicators, and multi-stock comparisons."
        )
    with c2:
        st.markdown(
            "**3. Statistical Research Lab**\n\n"
            "Return normality, rolling volatility & ARCH-LM clustering, correlation heatmaps, causal regimes, and 5 formal FDR-corrected hypotheses.\n\n"
            "**4. Machine Learning Lab**\n\n"
            "Experiment A (5-session return direction) & Experiment B (5-session volatility forecasting) with embargoed chronological & walk-forward validation."
        )
    with c3:
        st.markdown(
            "**5. Explainable AI (SHAP)**\n\n"
            "Global feature importance, dependence plots, individual prediction waterfalls, and regime-wise attribution shifts.\n\n"
            "**6. Research Findings**\n\n"
            "Data-driven synthesis of all computed evidence, statistical test outcomes, interpretations, and methodological limitations."
        )

    st.info("Use the sidebar navigation on the left to explore each of the 6 research modules.")
except FileNotFoundError as exc:
    st.error(str(exc))
