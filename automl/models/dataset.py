"""Dataset profiling data models."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class ColumnProfile(BaseModel):
    """Profile of a single column in the dataset."""

    name: str
    dtype: str
    missing_count: int
    missing_pct: float
    unique_count: int
    is_numeric: bool
    is_categorical: bool
    stats: Dict[str, float] = {}


class DatasetProfile(BaseModel):
    """Aggregate profile of the entire dataset."""

    n_rows: int
    n_cols: int
    columns: List[ColumnProfile]
    target_column: str
    class_distribution: Optional[Dict[str, int]] = None
    numeric_columns: List[str] = []
    categorical_columns: List[str] = []
    high_missing_columns: List[str] = []
