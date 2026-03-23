"""File I/O helpers for loading datasets."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_dataset(path: str) -> pd.DataFrame:
    """Load a dataset from a file path based on extension.

    Supports CSV, Excel (.xlsx/.xls), and Parquet files.
    """
    filepath = Path(path)
    if not filepath.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    suffix = filepath.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    elif suffix in (".xlsx", ".xls"):
        return pd.read_excel(path)
    elif suffix == ".parquet":
        return pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported file format: {suffix}. Use CSV, Excel, or Parquet.")
