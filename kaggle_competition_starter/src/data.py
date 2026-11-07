"""Starter data loading and dataset preparation routines."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Tuple


def get_data_dir() -> Path:
    """Find data directory whether running locally or on Kaggle."""
    if Path("/kaggle/input").exists():
        return Path("/kaggle/input")
    return Path(__file__).resolve().parents[1] / "data"


def load_raw_dataset(data_dir: Path | None = None) -> Any:
    """Load train/test data files. Update this for your competition format (CSV, JSON, images)."""
    root = data_dir or get_data_dir()
    print(f"[src.data] Looking for competition data in: {root}")
    # Example for tabular competitions:
    # train = pd.read_csv(root / 'train.csv')
    # test = pd.read_csv(root / 'test.csv')
    return {"data_dir": str(root)}
