"""Page 5: Explainable AI (SHAP)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.utils import (
    ACCENT_BLUE,
    NEG_RED,
    POS_GREEN,
    inject_terminal_css,
    load_json_report,
    load_parquet_artifact,
    style_plotly_figure,
)
from src.utils.config import CONFIG

st.set_page_config(page_title="Explainable AI | NEPSE Intelligence", layout="wide")
inject_terminal_css()

st.title("Explainable AI (SHAP)")

try:
    shap_rep = load_json_report("shap_results.json")
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

st.markdown(
    f'<div class="disclaimer-banner"><strong>Predictive Contribution vs. Causal Influence:</strong> '
    f'{shap_rep["causal_vs_predictive_disclaimer"]}</div>',
    unsafe_allow_html=True,
)

task_choice = st.radio(
    "Select Explained Experiment",
    ["Experiment A: Return Direction Classification", "Experiment B: Volatility Forecasting"],
    horizontal=True,
)
task_key = "classification_shap" if task_choice.startswith("Experiment A") else "volatility_shap"
file_prefix = "classification" if task_choice.startswith("Experiment A") else "volatility"
sec = shap_rep[task_key]

k1, k2, k3 = st.columns(3)
k1.metric("Primary Explained Model", sec["primary_explained_model"])
k2.metric("Volatility Feature Share of |SHAP|", f"{sec['feature_group_share']['volatility_features_pct']:.1f}%")
k3.metric("Volume Feature Share of |SHAP|", f"{sec['feature_group_share']['volume_features_pct']:.1f}%")

# Global Feature Importance
st.subheader("Global SHAP Feature Importance (Top 15)")
model_names = list(sec["global_importance_by_model"].keys())
sel_model = st.selectbox("Select Model for Global Importance", model_names, index=len(model_names) - 1)
imp_df = pd.DataFrame(sec["global_importance_by_model"][sel_model]).head(15).iloc[::-1]

fig_imp = go.Figure(
    go.Bar(
        x=imp_df["mean_abs_shap"],
        y=imp_df["feature"],
        orientation="h",
        marker_color=ACCENT_BLUE,
    )
)
style_plotly_figure(
    fig_imp,
    f"Top 15 Features by Mean |SHAP| — {sel_model}",
    "Mean |SHAP Value|",
    "Feature",
    height=460,
)
st.plotly_chart(fig_imp, use_container_width=True)

# Interactive Feature Dependence Plot
shap_sample_path = CONFIG.shap_dir / f"{file_prefix}_shap_sample.parquet"
if shap_sample_path.exists():
    sdf = load_parquet_artifact(shap_sample_path)
    top_feats = [x["feature"] for x in sec["global_importance_by_model"][sec["primary_explained_model"]][:15]]
    st.subheader(f"SHAP Feature Dependence ({sec['primary_explained_model']})")
    dep_feat = st.selectbox("Select Feature for Dependence Plot", top_feats, index=0)
    fig_dep = go.Figure(
        go.Scatter(
            x=sdf[dep_feat],
            y=sdf[f"shap_{dep_feat}"],
            mode="markers",
            marker=dict(
                color=sdf[f"shap_{dep_feat}"],
                colorscale="RdBu",
                cmid=0,
                size=5,
                opacity=0.65,
            ),
            text=sdf["symbol"] + " (" + sdf["date"] + ")",
        )
    )
    style_plotly_figure(
        fig_dep,
        f"SHAP Dependence Plot: {dep_feat}",
        f"{dep_feat} (Feature Value)",
        f"SHAP Value for {dep_feat}",
        height=390,
    )
    st.plotly_chart(fig_dep, use_container_width=True)

# Individual Prediction Waterfall Examples
st.markdown("---")
st.subheader("Individual Prediction Explanations (Top 10 Feature Contributions)")
examples = sec["individual_prediction_examples"]
case_labels = [f"{e['case']} — {e['symbol']} ({e['date']}, {e['market_regime']})" for e in examples]
chosen_idx = st.selectbox("Select Prediction Case", range(len(examples)), format_func=lambda i: case_labels[i])
ex = examples[chosen_idx]

ex_df = pd.DataFrame(ex["top_10_contributions"]).iloc[::-1]
colors = [POS_GREEN if v >= 0 else NEG_RED for v in ex_df["shap_value"]]
fig_wf = go.Figure(
    go.Bar(
        x=ex_df["shap_value"],
        y=ex_df["feature"],
        orientation="h",
        marker_color=colors,
    )
)
style_plotly_figure(
    fig_wf,
    f"Local SHAP Contributions: {ex['symbol']} on {ex['date']} (Base = {ex['base_value']:.4f}, Margin = {ex['prediction_margin']:.4f})",
    "SHAP Contribution",
    "Feature",
    height=380,
)
st.plotly_chart(fig_wf, use_container_width=True)

# Regime-Wise Feature Importance Comparison
st.markdown("---")
st.subheader("Feature Importance Across Causal Market Regimes")
reg_cols = st.columns(max(1, len(sec["regime_wise_top_features"])))
for col, (reg_name, items) in zip(reg_cols, sec["regime_wise_top_features"].items()):
    with col:
        st.markdown(f"**{reg_name}**")
        st.dataframe(pd.DataFrame(items), use_container_width=True, hide_index=True)
