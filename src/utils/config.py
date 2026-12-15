"""Centralized configuration for NEPSE Intelligence."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ProjectConfig:
    """Immutable configuration settings for reproducible research pipelines."""

    project_root: Path = field(
        default_factory=lambda: Path(__file__).resolve().parents[2]
    )
    kaggle_dataset_slug: str = "rohankasichhwa/nepse-daily-stock-data-2012-2025"
    kaggle_download_url: str = (
        "https://www.kaggle.com/api/v1/datasets/download/"
        "rohankasichhwa/nepse-daily-stock-data-2012-2025"
    )

    # Reproducibility & Modeling
    random_seed: int = 42
    target_horizon: int = 5
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    embargo_sessions: int = 5
    walk_forward_splits: int = 5

    # Data Quality Thresholds
    extreme_return_threshold: float = 0.15  # NEPSE daily circuit limit is +/-10%
    min_sessions_for_analysis: int = 60
    min_sessions_for_correlation: int = 250

    # Volatility & Technical Windows
    volatility_windows: tuple[int, ...] = (5, 20, 60)
    return_windows: tuple[int, ...] = (5, 10, 20)
    lag_returns: tuple[int, ...] = (1, 2, 3, 5, 10)
    default_annualization_days: int = 240  # Overridden by empirical NEPSE sessions/yr when logged

    @property
    def data_raw_dir(self) -> Path:
        return self.project_root / "data" / "raw"

    @property
    def data_interim_dir(self) -> Path:
        return self.project_root / "data" / "interim"

    @property
    def data_processed_dir(self) -> Path:
        return self.project_root / "data" / "processed"

    @property
    def models_dir(self) -> Path:
        return self.project_root / "models"

    @property
    def reports_dir(self) -> Path:
        return self.project_root / "reports"

    @property
    def shap_dir(self) -> Path:
        return self.reports_dir / "shap"

    def ensure_directories(self) -> None:
        """Create required output directories if they do not exist."""
        for path in (
            self.data_raw_dir,
            self.data_interim_dir,
            self.data_processed_dir,
            self.models_dir / "classification",
            self.models_dir / "regression",
            self.reports_dir,
            self.shap_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


CONFIG = ProjectConfig()
