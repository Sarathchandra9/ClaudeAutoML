"""Model Selection Agent — picks candidate models based on task type and data characteristics."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple, Type

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge

from automl.core.agent import BaseAgent
from automl.core.config import PipelineConfig
from automl.core.message import Context
from automl.models.task import TaskType
from automl.utils.logging import log_info, log_success, log_warning


# Optional imports for XGBoost and LightGBM
try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    from lightgbm import LGBMClassifier, LGBMRegressor
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False


def _get_classification_candidates() -> List[Tuple[str, type, Dict[str, Any]]]:
    """Return candidate models and param grids for classification."""
    candidates = [
        (
            "LogisticRegression",
            LogisticRegression,
            {
                "C": [0.01, 0.1, 1.0, 10.0],
                "max_iter": [500],
                "solver": ["lbfgs"],
            },
        ),
        (
            "RandomForest",
            RandomForestClassifier,
            {
                "n_estimators": [50, 100, 200],
                "max_depth": [5, 10, 20, None],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
            },
        ),
        (
            "GradientBoosting",
            GradientBoostingClassifier,
            {
                "n_estimators": [50, 100, 200],
                "learning_rate": [0.01, 0.05, 0.1, 0.2],
                "max_depth": [3, 5, 7],
                "subsample": [0.8, 1.0],
            },
        ),
    ]

    if HAS_XGBOOST:
        candidates.append((
            "XGBoost",
            XGBClassifier,
            {
                "n_estimators": [50, 100, 200],
                "learning_rate": [0.01, 0.05, 0.1, 0.2],
                "max_depth": [3, 5, 7],
                "subsample": [0.8, 1.0],
                "colsample_bytree": [0.8, 1.0],
                "eval_metric": ["logloss"],
            },
        ))

    if HAS_LIGHTGBM:
        candidates.append((
            "LightGBM",
            LGBMClassifier,
            {
                "n_estimators": [50, 100, 200],
                "learning_rate": [0.01, 0.05, 0.1, 0.2],
                "max_depth": [3, 5, 7, -1],
                "num_leaves": [31, 50, 100],
                "subsample": [0.8, 1.0],
                "verbose": [-1],
            },
        ))

    return candidates


def _get_regression_candidates() -> List[Tuple[str, type, Dict[str, Any]]]:
    """Return candidate models and param grids for regression."""
    candidates = [
        (
            "Ridge",
            Ridge,
            {
                "alpha": [0.01, 0.1, 1.0, 10.0, 100.0],
            },
        ),
        (
            "RandomForest",
            RandomForestRegressor,
            {
                "n_estimators": [50, 100, 200],
                "max_depth": [5, 10, 20, None],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
            },
        ),
        (
            "GradientBoosting",
            GradientBoostingRegressor,
            {
                "n_estimators": [50, 100, 200],
                "learning_rate": [0.01, 0.05, 0.1, 0.2],
                "max_depth": [3, 5, 7],
                "subsample": [0.8, 1.0],
            },
        ),
    ]

    if HAS_XGBOOST:
        candidates.append((
            "XGBoost",
            XGBRegressor,
            {
                "n_estimators": [50, 100, 200],
                "learning_rate": [0.01, 0.05, 0.1, 0.2],
                "max_depth": [3, 5, 7],
                "subsample": [0.8, 1.0],
                "colsample_bytree": [0.8, 1.0],
            },
        ))

    if HAS_LIGHTGBM:
        candidates.append((
            "LightGBM",
            LGBMRegressor,
            {
                "n_estimators": [50, 100, 200],
                "learning_rate": [0.01, 0.05, 0.1, 0.2],
                "max_depth": [3, 5, 7, -1],
                "num_leaves": [31, 50, 100],
                "subsample": [0.8, 1.0],
                "verbose": [-1],
            },
        ))

    return candidates


class ModelSelectionAgent(BaseAgent):
    """Selects candidate models based on task type and dataset characteristics."""

    name = "ModelSelectionAgent"

    @property
    def requires(self) -> list[str]:
        return ["task_type", "X_train"]

    @property
    def produces(self) -> list[str]:
        return ["candidate_models", "scoring_metric"]

    def __init__(self, config: PipelineConfig):
        self.config = config

    def _execute(self, context: Context) -> Context:
        task_type: TaskType = context.get("task_type")
        X_train = context.get("X_train")
        n_samples, n_features = X_train.shape

        # Get candidates based on task type
        if task_type == TaskType.CLASSIFICATION:
            candidates = _get_classification_candidates()
        else:
            candidates = _get_regression_candidates()

        # Heuristic: for tiny datasets, prefer simpler models
        if n_samples < 100:
            log_info("Small dataset detected — prioritizing simpler models")
            # Keep only first 3 (simpler) models
            candidates = candidates[:3]

        # Limit to max_models
        candidates = candidates[: self.config.max_models]

        # Determine scoring metric
        scoring = self._select_metric(task_type)

        model_names = [c[0] for c in candidates]
        log_success(f"Selected {len(candidates)} candidate models: {model_names}")
        log_info(f"Scoring metric: {scoring}")

        if not HAS_XGBOOST:
            log_warning("XGBoost not available — skipping")
        if not HAS_LIGHTGBM:
            log_warning("LightGBM not available — skipping")

        context.set("candidate_models", candidates)
        context.set("scoring_metric", scoring)
        return context

    def _select_metric(self, task_type: TaskType) -> str:
        """Select the scoring metric."""
        if self.config.metric:
            return self.config.metric

        if task_type == TaskType.CLASSIFICATION:
            return "f1_weighted"
        else:
            return "neg_root_mean_squared_error"
