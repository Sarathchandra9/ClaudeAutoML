"""EDA Agent — performs exploratory data analysis and auto-detects task type."""

from __future__ import annotations

import numpy as np
import pandas as pd

from automl.core.agent import BaseAgent
from automl.core.config import PipelineConfig
from automl.core.message import AgentMessage, AgentStatus, Context
from automl.models.dataset import ColumnProfile, DatasetProfile
from automl.models.task import TaskType
from automl.utils.logging import log_info, log_success, log_warning, print_table


class EDAAgent(BaseAgent):
    """Profiles the dataset and auto-detects the task type."""

    name = "EDAAgent"

    @property
    def requires(self) -> list[str]:
        return ["raw_dataframe"]

    @property
    def produces(self) -> list[str]:
        return ["dataset_profile", "task_type"]

    def __init__(self, config: PipelineConfig):
        self.config = config

    def _execute(self, context: Context) -> Context:
        df: pd.DataFrame = context.get("raw_dataframe")
        target = self.config.target_column

        # Profile each column
        column_profiles = []
        numeric_cols = []
        categorical_cols = []
        high_missing = []

        for col in df.columns:
            is_numeric = pd.api.types.is_numeric_dtype(df[col])
            is_categorical = not is_numeric or df[col].nunique() < 10
            missing_count = int(df[col].isna().sum())
            missing_pct = missing_count / len(df) if len(df) > 0 else 0.0

            stats = {}
            if is_numeric and not df[col].isna().all():
                stats = {
                    "mean": float(df[col].mean()),
                    "std": float(df[col].std()) if len(df) > 1 else 0.0,
                    "min": float(df[col].min()),
                    "max": float(df[col].max()),
                    "median": float(df[col].median()),
                }

            profile = ColumnProfile(
                name=col,
                dtype=str(df[col].dtype),
                missing_count=missing_count,
                missing_pct=round(missing_pct, 4),
                unique_count=int(df[col].nunique()),
                is_numeric=is_numeric,
                is_categorical=is_categorical and col != target,
                stats=stats,
            )
            column_profiles.append(profile)

            if col != target:
                if is_numeric and not is_categorical:
                    numeric_cols.append(col)
                else:
                    categorical_cols.append(col)

            if missing_pct > self.config.missing_threshold:
                high_missing.append(col)

        # Detect task type
        task_type = self._detect_task_type(df, target)
        if self.config.task_type:
            task_type = TaskType(self.config.task_type)
            log_info(f"Using user-specified task type: {task_type.value}")
        else:
            log_info(f"Auto-detected task type: {task_type.value}")

        # Class distribution for classification
        class_dist = None
        if task_type == TaskType.CLASSIFICATION:
            class_dist = df[target].value_counts().to_dict()
            class_dist = {str(k): int(v) for k, v in class_dist.items()}

            # Warn about class imbalance
            if class_dist:
                max_count = max(class_dist.values())
                min_count = min(class_dist.values())
                if max_count > 3 * min_count:
                    log_warning("Class imbalance detected — consider using stratified sampling")

        dataset_profile = DatasetProfile(
            n_rows=len(df),
            n_cols=len(df.columns),
            columns=column_profiles,
            target_column=target,
            class_distribution=class_dist,
            numeric_columns=numeric_cols,
            categorical_columns=categorical_cols,
            high_missing_columns=high_missing,
        )

        # Print summary table
        if self.config.verbose:
            self._print_summary(dataset_profile, task_type)

        context.set("dataset_profile", dataset_profile)
        context.set("task_type", task_type)
        log_success(f"EDA complete: {len(numeric_cols)} numeric, {len(categorical_cols)} categorical features")
        return context

    def _detect_task_type(self, df: pd.DataFrame, target: str) -> TaskType:
        """Auto-detect classification vs regression from the target column."""
        col = df[target].dropna()

        # String/object/bool/category targets are always classification
        if not pd.api.types.is_numeric_dtype(col):
            return TaskType.CLASSIFICATION

        # Numeric with few unique values → classification
        n_unique = col.nunique()
        if n_unique <= 20 and n_unique / len(col) < 0.05:
            return TaskType.CLASSIFICATION

        # Integer-only with low cardinality → classification
        if pd.api.types.is_integer_dtype(col) and n_unique <= 20:
            return TaskType.CLASSIFICATION

        return TaskType.REGRESSION

    def _print_summary(self, profile: DatasetProfile, task_type: TaskType) -> None:
        """Print a summary table of the dataset."""
        rows = []
        for col in profile.columns:
            rows.append([
                col.name,
                col.dtype,
                str(col.missing_count),
                f"{col.missing_pct:.1%}",
                str(col.unique_count),
            ])
        print_table(
            f"Dataset Summary ({profile.n_rows} rows × {profile.n_cols} cols) | Task: {task_type.value}",
            ["Column", "Type", "Missing", "Missing %", "Unique"],
            rows,
        )
