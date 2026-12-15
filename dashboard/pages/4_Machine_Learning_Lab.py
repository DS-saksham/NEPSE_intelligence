"""Page 4: Machine Learning Lab."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.utils import (
    ACCENT_AMBER,
    ACCENT_BLUE,
    NEG_RED,
    POS_GREEN,
    inject_terminal_css,
    load_json_report,
    load_parquet_artifact,
    style_plotly_figure,
)
from src.utils.config import CONFIG

st.set_page_config(page_title="Machine Learning Lab | NEPSE Intelligence", layout="wide")
inject_terminal_css()

st.title("Machine Learning Lab")
st.markdown(
    '<div class="disclaimer-banner">'
    "<strong>Experimental Estimates Only:</strong> All ML models are evaluated strictly chronologically "
    "(70/15/15 panel split with 5-session embargo + 5-fold expanding walk-forward validation). "
    "Predictions are experimental research estimates and NOT guaranteed trading outcomes."
    "</div>",
    unsafe_allow_html=True,
)

try:
    cls_rep = load_json_report("ml_classification_results.json")
    reg_rep = load_json_report("ml_volatility_results.json")
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

exp_choice = st.radio(
    "Select Experiment",
    [
        "Experiment A: Five-Session Return Direction Classification",
        "Experiment B: Five-Session Realized Volatility Forecasting",
    ],
    horizontal=True,
)

if exp_choice.startswith("Experiment A"):
    sp = cls_rep["split_summary"]
    st.caption(
        f"Train: {sp['train_period']} ({sp['train_rows']:,} rows) | "
        f"Val: {sp['val_period']} ({sp['val_rows']:,} rows) | "
        f"Test: {sp['test_period']} ({sp['test_rows']:,} rows) | Embargo: {sp['embargo_sessions']} sessions"
    )

    st.subheader("Untouched Test Set Model Comparison")
    rows = []
    for mname, m in cls_rep["test_metrics"].items():
        rows.append(
            {
                "Model": mname,
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "F1-Score": m["f1_score"],
                "ROC-AUC": m["roc_auc"],
                "PR-AUC": m["pr_auc"],
                "Brier Score": m["brier_score"],
            }
        )
    comp_df = pd.DataFrame(rows)
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    best_m = cls_rep["selected_best_model_by_val_auc"]
    c1, c2 = st.columns(2)
    with c1:
        cm = cls_rep["test_metrics"][best_m]["confusion_matrix"]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=["Pred 0 (<=0)", "Pred 1 (>0)"],
                y=["Actual 0 (<=0)", "Actual 1 (>0)"],
                text=cm,
                texttemplate="%{text:,}",
                colorscale="Blues",
            )
        )
        style_plotly_figure(fig_cm, f"Confusion Matrix — {best_m} (Test Set)", "Predicted", "Actual", height=360)
        st.plotly_chart(fig_cm, use_container_width=True)

    with c2:
        cal = cls_rep["test_metrics"][best_m]["calibration_curve"]
        fig_cal = go.Figure()
        fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect Calibration", line=dict(color="#64748b", dash="dash")))
        fig_cal.add_trace(
            go.Scatter(
                x=cal["mean_predicted_prob"],
                y=cal["fraction_of_positives"],
                mode="lines+markers",
                name=best_m,
                line=dict(color=ACCENT_BLUE, width=2),
            )
        )
        style_plotly_figure(fig_cal, f"Probability Calibration Curve — {best_m}", "Mean Predicted Probability", "Empirical Positive Rate", height=360)
        st.plotly_chart(fig_cal, use_container_width=True)

    st.subheader("Walk-Forward Expanding-Window Validation (ROC-AUC by Fold)")
    wf_rows = []
    for f in cls_rep["walk_forward_validation"]:
        row = {"Fold": f"Fold {f['fold_id']} ({f['test_period']})"}
        for mname, mm in f["models"].items():
            row[mname] = mm["roc_auc"]
        wf_rows.append(row)
    wf_df = pd.DataFrame(wf_rows)
    st.dataframe(wf_df, use_container_width=True, hide_index=True)

    st.subheader(f"Per-Company Test Performance ({best_m})")
    pc_df = pd.DataFrame(cls_rep["best_model_per_company_test"])
    st.dataframe(pc_df.head(20), use_container_width=True, hide_index=True)

else:
    sp = reg_rep["split_summary"]
    st.caption(
        f"Train: {sp['train_period']} ({sp['train_rows']:,} rows) | "
        f"Val: {sp['val_period']} ({sp['val_rows']:,} rows) | "
        f"Test: {sp['test_period']} ({sp['test_rows']:,} rows) | Embargo: {sp['embargo_sessions']} sessions"
    )

    st.subheader("Untouched Test Set Volatility Forecasting Comparison")
    rows = []
    for mname, m in reg_rep["test_metrics"].items():
        rows.append(
            {
                "Model": mname,
                "MAE": m["mae"],
                "RMSE": m["rmse"],
                "R-Squared": m["r2"],
                "Mean Actual Vol": m["mean_actual"],
                "Mean Pred Vol": m["mean_predicted"],
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    best_m = reg_rep["selected_best_model_by_val_rmse"]
    pred_path = CONFIG.data_processed_dir / "volatility_test_preds.parquet"
    if pred_path.exists():
        vdf = load_parquet_artifact(pred_path)
        sample_v = vdf.sample(n=min(3000, len(vdf)), random_state=42)
        c1, c2 = st.columns(2)
        with c1:
            fig_sc = go.Figure()
            fig_sc.add_trace(
                go.Scatter(
                    x=sample_v["actual_vol_5d"] * 100,
                    y=sample_v["pred_vol_5d"] * 100,
                    mode="markers",
                    marker=dict(color=ACCENT_BLUE, size=4, opacity=0.45),
                    name=best_m,
                )
            )
            max_v = float(np.nanpercentile(sample_v["actual_vol_5d"] * 100, 99))
            fig_sc.add_trace(go.Scatter(x=[0, max_v], y=[0, max_v], mode="lines", name="Ideal y=x", line=dict(color=NEG_RED, dash="dash")))
            style_plotly_figure(fig_sc, f"Predicted vs Actual 5-Session Volatility ({best_m})", "Actual 5d Volatility (%)", "Predicted 5d Volatility (%)", height=380)
            st.plotly_chart(fig_sc, use_container_width=True)

        with c2:
            reg_tbl = pd.DataFrame(reg_rep["best_model_by_volatility_regime_test"])
            fig_rb = go.Figure(
                go.Bar(x=reg_tbl["regime"], y=reg_tbl["rmse"] * 100, marker_color=[POS_GREEN, ACCENT_AMBER, NEG_RED])
            )
            style_plotly_figure(fig_rb, f"Test RMSE by Volatility Regime ({best_m})", "Volatility Regime (Train Quantiles)", "RMSE (% Daily Vol)", height=380)
            st.plotly_chart(fig_rb, use_container_width=True)

    st.subheader("Walk-Forward Validation (RMSE by Fold)")
    wf_rows = []
    for f in reg_rep["walk_forward_validation"]:
        row = {"Fold": f"Fold {f['fold_id']} ({f['test_period']})"}
        for mname, mm in f["models"].items():
            row[mname] = mm["rmse"]
        wf_rows.append(row)
    st.dataframe(pd.DataFrame(wf_rows), use_container_width=True, hide_index=True)
