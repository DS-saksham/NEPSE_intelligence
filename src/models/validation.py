"""Leakage-free chronological panel splitting and walk-forward validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.utils.config import CONFIG


@dataclass(frozen=True)
class ChronologicalSplit:
    """Indices and date boundaries for a 70/15/15 chronological split with embargo."""

    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    train_start: str
    train_end: str
    val_start: str
    val_end: str
    test_start: str
    test_end: str
    embargo_sessions: int


@dataclass(frozen=True)
class WalkForwardFold:
    """Single expanding-window walk-forward fold with embargo."""

    fold_id: int
    train_idx: np.ndarray
    test_idx: np.ndarray
    train_start: str
    train_end: str
    test_start: str
    test_end: str


def chronological_panel_split(
    df: pd.DataFrame,
    train_ratio: float = CONFIG.train_ratio,
    val_ratio: float = CONFIG.val_ratio,
    embargo_sessions: int = CONFIG.embargo_sessions,
) -> ChronologicalSplit:
    """Split a multi-stock panel strictly chronologically by unique trading dates.

    Enforces an embargo gap so that training rows whose 5-session forward label
    extends into the validation window are excluded from training (and likewise
    between validation and test).
    """
    unique_dates = np.sort(pd.to_datetime(df["date"]).unique())
    n_dates = len(unique_dates)
    if n_dates < 30:
        raise ValueError(f"Insufficient unique trading dates ({n_dates}) for chronological splitting.")

    train_end_pos = int(n_dates * train_ratio)
    val_end_pos = int(n_dates * (train_ratio + val_ratio))

    val_start_date = pd.Timestamp(unique_dates[train_end_pos])
    test_start_date = pd.Timestamp(unique_dates[val_end_pos])

    # Embargo cutoff dates: ensure target_end_date < next split's start date
    train_date_cutoff = pd.Timestamp(unique_dates[max(0, train_end_pos - embargo_sessions)])
    val_date_cutoff = pd.Timestamp(unique_dates[max(train_end_pos, val_end_pos - embargo_sessions)])

    dates = pd.to_datetime(df["date"])
    if "target_end_date" in df.columns:
        t_end = pd.to_datetime(df["target_end_date"])
        train_mask = (dates < train_date_cutoff) & (t_end < val_start_date)
        val_mask = (dates >= val_start_date) & (dates < val_date_cutoff) & (t_end < test_start_date)
    else:
        train_mask = dates < train_date_cutoff
        val_mask = (dates >= val_start_date) & (dates < val_date_cutoff)

    test_mask = dates >= test_start_date

    train_idx = np.flatnonzero(train_mask.values)
    val_idx = np.flatnonzero(val_mask.values)
    test_idx = np.flatnonzero(test_mask.values)

    return ChronologicalSplit(
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        train_start=str(dates.iloc[train_idx].min().date()) if len(train_idx) else "",
        train_end=str(dates.iloc[train_idx].max().date()) if len(train_idx) else "",
        val_start=str(dates.iloc[val_idx].min().date()) if len(val_idx) else "",
        val_end=str(dates.iloc[val_idx].max().date()) if len(val_idx) else "",
        test_start=str(dates.iloc[test_idx].min().date()) if len(test_idx) else "",
        test_end=str(dates.iloc[test_idx].max().date()) if len(test_idx) else "",
        embargo_sessions=embargo_sessions,
    )


def generate_walk_forward_folds(
    df: pd.DataFrame,
    n_splits: int = CONFIG.walk_forward_splits,
    min_train_ratio: float = 0.40,
    embargo_sessions: int = CONFIG.embargo_sessions,
) -> list[WalkForwardFold]:
    """Generate expanding-window chronological walk-forward folds with embargo."""
    unique_dates = np.sort(pd.to_datetime(df["date"]).unique())
    n_dates = len(unique_dates)
    start_eval_pos = int(n_dates * min_train_ratio)
    remaining = n_dates - start_eval_pos
    step = max(1, remaining // n_splits)

    dates = pd.to_datetime(df["date"])
    t_end = pd.to_datetime(df["target_end_date"]) if "target_end_date" in df.columns else None

    folds: list[WalkForwardFold] = []
    for k in range(n_splits):
        eval_start_pos = start_eval_pos + k * step
        eval_end_pos = min(n_dates, eval_start_pos + step) if k < n_splits - 1 else n_dates
        if eval_start_pos >= n_dates or eval_start_pos - embargo_sessions <= 0:
            break

        eval_start_date = pd.Timestamp(unique_dates[eval_start_pos])
        eval_end_date = pd.Timestamp(unique_dates[eval_end_pos - 1])
        train_cutoff_date = pd.Timestamp(unique_dates[eval_start_pos - embargo_sessions])

        if t_end is not None:
            train_mask = (dates < train_cutoff_date) & (t_end < eval_start_date)
        else:
            train_mask = dates < train_cutoff_date

        test_mask = (dates >= eval_start_date) & (dates <= eval_end_date)

        train_idx = np.flatnonzero(train_mask.values)
        test_idx = np.flatnonzero(test_mask.values)
        if len(train_idx) == 0 or len(test_idx) == 0:
            continue

        folds.append(
            WalkForwardFold(
                fold_id=k + 1,
                train_idx=train_idx,
                test_idx=test_idx,
                train_start=str(dates.iloc[train_idx].min().date()),
                train_end=str(dates.iloc[train_idx].max().date()),
                test_start=str(dates.iloc[test_idx].min().date()),
                test_end=str(dates.iloc[test_idx].max().date()),
            )
        )
    return folds


def split_summary_dict(split: ChronologicalSplit) -> dict[str, Any]:
    """Serialize split metadata for experiment reports."""
    return {
        "train_rows": int(len(split.train_idx)),
        "val_rows": int(len(split.val_idx)),
        "test_rows": int(len(split.test_idx)),
        "train_period": f"{split.train_start} to {split.train_end}",
        "val_period": f"{split.val_start} to {split.val_end}",
        "test_period": f"{split.test_start} to {split.test_end}",
        "embargo_sessions": split.embargo_sessions,
    }
