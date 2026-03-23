"""Data Ingestion Agent — loads and validates datasets."""

from __future__ import annotations

import pandas as pd

from automl.core.agent import BaseAgent
from automl.core.config import PipelineConfig
from automl.core.message import AgentMessage, AgentStatus, Context
from automl.utils.io import load_dataset
from automl.utils.logging import log_info, log_success, log_warning


class DataIngestionAgent(BaseAgent):
    """Loads data from file or DataFrame, validates structure, and reports basic stats."""

    name = "DataIngestionAgent"

    @property
    def produces(self) -> list[str]:
        return ["raw_dataframe"]

    def __init__(self, config: PipelineConfig):
        self.config = config

    def _execute(self, context: Context) -> Context:
        # Load from file or use provided DataFrame
        if context.has("raw_dataframe"):
            df = context.get("raw_dataframe")
            log_info("Using provided DataFrame")
        elif context.has("data_path"):
            path = context.get("data_path")
            log_info(f"Loading data from: {path}")
            df = load_dataset(path)
        else:
            raise ValueError("No data source provided. Set 'data_path' or 'raw_dataframe' in context.")

        # Validate
        if df.empty:
            raise ValueError("Dataset is empty")

        if self.config.target_column not in df.columns:
            raise ValueError(
                f"Target column '{self.config.target_column}' not found. "
                f"Available columns: {list(df.columns)}"
            )

        # Drop completely empty columns
        empty_cols = [c for c in df.columns if df[c].isna().all()]
        if empty_cols:
            log_warning(f"Dropping {len(empty_cols)} completely empty columns: {empty_cols}")
            df = df.drop(columns=empty_cols)

        # Drop duplicate rows
        n_dupes = df.duplicated().sum()
        if n_dupes > 0:
            log_info(f"Removing {n_dupes} duplicate rows")
            df = df.drop_duplicates().reset_index(drop=True)

        log_success(f"Loaded dataset: {df.shape[0]} rows × {df.shape[1]} columns")

        context.set("raw_dataframe", df)
        context.log(
            AgentMessage(
                agent_name=self.name,
                status=AgentStatus.COMPLETED,
                summary=f"Loaded {df.shape[0]}×{df.shape[1]} dataset",
                details={"rows": df.shape[0], "cols": df.shape[1], "columns": list(df.columns)},
            )
        )
        return context
