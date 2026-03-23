"""Preprocessing Agent — handles missing values, splits data, and detects outliers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from automl.core.agent import BaseAgent
from automl.core.config import PipelineConfig
from automl.core.message import Context
from automl.models.dataset import DatasetProfile
from automl.models.task import TaskType
from automl.utils.logging import log_info, log_success, log_warning


class PreprocessingAgent(BaseAgent):
    """Cleans data, handles missing values, and splits into train/test."""

    name = "PreprocessingAgent"

    @property
    def requires(self) -> list[str]:
        return ["raw_dataframe", "dataset_profile", "task_type"]

    @property
    def produces(self) -> list[str]:
        return ["train_df", "test_df"]

    def __init__(self, config: PipelineConfig):
        self.config = config

    def _execute(self, context: Context) -> Context:
        df: pd.DataFrame = context.get("raw_dataframe").copy()
        profile: DatasetProfile = context.get("dataset_profile")
        task_type: TaskType = context.get("task_type")
        target = self.config.target_column

        # Drop high-missing columns
        if profile.high_missing_columns:
            cols_to_drop = [c for c in profile.high_missing_columns if c != target]
            if cols_to_drop:
                log_warning(f"Dropping {len(cols_to_drop)} high-missing columns: {cols_to_drop}")
                df = df.drop(columns=cols_to_drop)

        # Drop rows where target is missing
        target_missing = df[target].isna().sum()
        if target_missing > 0:
            log_info(f"Dropping {target_missing} rows with missing target values")
            df = df.dropna(subset=[target]).reset_index(drop=True)

        # Impute missing values
        df = self._impute_missing(df, target)

        # Train/test split
        stratify = df[target] if task_type == TaskType.CLASSIFICATION else None
        # For stratification, ensure minimum class count
        if stratify is not None:
            min_class_count = stratify.value_counts().min()
            if min_class_count < 2:
                log_warning("Some classes have <2 samples; disabling stratification")
                stratify = None

        train_df, test_df = train_test_split(
            df,
            test_size=self.config.test_size,
            random_state=self.config.random_state,
            stratify=stratify,
        )
        train_df = train_df.reset_index(drop=True)
        test_df = test_df.reset_index(drop=True)

        log_success(f"Split data: {len(train_df)} train / {len(test_df)} test samples")

        context.set("train_df", train_df)
        context.set("test_df", test_df)
        return context

    def _impute_missing(self, df: pd.DataFrame, target: str) -> pd.DataFrame:
        """Impute missing values: median for numeric, mode for categorical."""
        imputed_cols = []
        for col in df.columns:
            if col == target:
                continue
            missing = df[col].isna().sum()
            if missing == 0:
                continue

            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            else:
                mode_val = df[col].mode()
                fill_val = mode_val.iloc[0] if not mode_val.empty else "unknown"
                df[col] = df[col].fillna(fill_val)
            imputed_cols.append(col)

        if imputed_cols:
            log_info(f"Imputed missing values in {len(imputed_cols)} columns")
        return df
