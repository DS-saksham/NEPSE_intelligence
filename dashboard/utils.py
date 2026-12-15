"""Shared utilities, cached loaders, and quantitative terminal styling for the Streamlit dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.utils.config import CONFIG

# Quantitative Terminal Color Palette
BG_DARK = "#0b1120"
BG_PANEL = "#111827"
GRID_COLOR = "#1e293b"
TEXT_PRIMARY = "#e2e8f0"
TEXT_MUTED = "#94a3b8"
ACCENT_BLUE = "#38bdf8"
ACCENT_AMBER = "#f59e0b"
POS_GREEN = "#22c55e"
NEG_RED = "#ef4444"


def inject_terminal_css() -> None:
    """Apply clean, minimal quantitative terminal CSS."""
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1360px; }
        div[data-testid="stMetric"] {
            background-color: #111827;
            border: 1px solid #1e293b;
            border-radius: 8px;
            padding: 0.85rem 1rem;
        }
        div[data-testid="stMetricLabel"] { color: #94a3b8; font-size: 0.82rem; }
        div[data-testid="stMetricValue"] { color: #f8fafc; font-size: 1.45rem; font-weight: 600; }
        .disclaimer-banner {
            background-color: #111827;
            border-left: 3px solid #38bdf8;
            padding: 0.75rem 1rem;
            border-radius: 4px;
            color: #cbd5e1;
            font-size: 0.88rem;
            margin-bottom: 1rem;
        }
        .section-caption {
            color: #94a3b8;
            font-size: 0.9rem;
            margin-top: -0.4rem;
            margin-bottom: 0.8rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_figure(
    fig: go.Figure,
    title: str,
    xaxis_title: str = "",
    yaxis_title: str = "",
    height: int = 440,
) -> go.Figure:
    """Apply consistent dark quantitative terminal layout to every Plotly chart."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=TEXT_PRIMARY), x=0.01),
        paper_bgcolor=BG_PANEL,
        plot_bgcolor=BG_DARK,
        font=dict(color=TEXT_PRIMARY, size=12),
        height=height,
        margin=dict(l=55, r=25, t=50, b=45),
        xaxis=dict(
            title=xaxis_title,
            gridcolor=GRID_COLOR,
            zerolinecolor=GRID_COLOR,
            showline=True,
            linecolor=GRID_COLOR,
        ),
        yaxis=dict(
            title=yaxis_title,
            gridcolor=GRID_COLOR,
            zerolinecolor=GRID_COLOR,
            showline=True,
            linecolor=GRID_COLOR,
        ),
        legend=dict(
            bgcolor="rgba(17, 24, 39, 0.8)",
            bordercolor=GRID_COLOR,
            borderwidth=1,
        ),
        hovermode="x unified",
    )
    return fig


@st.cache_resource(show_spinner="Preparing historical NEPSE dataset for first-time startup...")
def ensure_processed_data() -> None:
    """Download raw data and build processed parquet files if absent (e.g. on Streamlit Cloud)."""
    clean_path = CONFIG.data_processed_dir / "nepse_clean.parquet"
    feat_path = CONFIG.data_processed_dir / "features_panel.parquet"
    if clean_path.exists() and feat_path.exists():
        return

    from src.data.download_data import download_nepse_dataset
    from src.data.preprocess import run_preprocessing
    from src.features.feature_pipeline import build_feature_dataset

    CONFIG.ensure_directories()
    download_nepse_dataset(force=False)
    clean_df, _ = run_preprocessing()
    build_feature_dataset(clean_df, save_output=True)


@st.cache_data(show_spinner=False)
def load_clean_panel() -> pd.DataFrame:
    path = CONFIG.data_processed_dir / "nepse_clean.parquet"
    if not path.exists():
        ensure_processed_data()
    if not path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset missing at {path}. Run `python -m src.run_pipeline` first."
        )
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data(show_spinner=False)
def load_features_panel() -> pd.DataFrame:
    path = CONFIG.data_processed_dir / "features_panel.parquet"
    if not path.exists():
        ensure_processed_data()
    if not path.exists():
        raise FileNotFoundError(
            f"Features dataset missing at {path}. Run `python -m src.run_pipeline` first."
        )
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data(show_spinner=False)
def load_json_report(filename: str) -> dict[str, Any]:
    path = CONFIG.reports_dir / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Report file missing at {path}. Run `python -m src.run_pipeline` to generate all reports."
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_parquet_artifact(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Artifact missing at {path}. Run `python -m src.run_pipeline` first."
        )
    return pd.read_parquet(path)
