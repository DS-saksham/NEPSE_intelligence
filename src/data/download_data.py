"""Reproducible downloader for the NEPSE Kaggle dataset."""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path
from typing import Optional
import urllib.request

from src.utils.config import CONFIG
from src.utils.logging import get_logger

logger = get_logger(__name__)


def download_nepse_dataset(
    raw_dir: Optional[Path] = None,
    force: bool = False,
) -> Path:
    """Download and extract the NEPSE daily stock dataset from Kaggle.

    Never overwrites existing raw CSV files unless ``force=True``.
    """
    target_dir = raw_dir or CONFIG.data_raw_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    existing_csvs = sorted(target_dir.glob("*.csv"))
    if existing_csvs and not force:
        logger.info(
            "Found %d existing raw CSV files in %s; skipping download (use force=True to re-download).",
            len(existing_csvs),
            target_dir,
        )
        return target_dir

    zip_path = target_dir / "nepse_dataset.zip"
    logger.info("Downloading dataset from %s", CONFIG.kaggle_download_url)

    try:
        req = urllib.request.Request(
            CONFIG.kaggle_download_url,
            headers={"User-Agent": "NEPSE-Intelligence-Research/1.0"},
        )
        with urllib.request.urlopen(req, timeout=120) as response, open(zip_path, "wb") as out_f:
            shutil.copyfileobj(response, out_f)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to download dataset from {CONFIG.kaggle_download_url}. "
            "Check network access or download manually from Kaggle into data/raw/."
        ) from exc

    logger.info("Extracting archive %s into %s", zip_path, target_dir)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)

    zip_path.unlink(missing_ok=True)
    extracted_csvs = sorted(target_dir.glob("*.csv"))
    logger.info("Successfully extracted %d CSV files.", len(extracted_csvs))
    return target_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download NEPSE Kaggle dataset into data/raw/.")
    parser.add_argument("--force", action="store_true", help="Re-download even if CSVs already exist.")
    args = parser.parse_args()
    download_nepse_dataset(force=args.force)
