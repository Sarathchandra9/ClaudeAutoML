"""Evaluation Agent — evaluates trained models on the test set and ranks them."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)

from automl.core.agent import BaseAgent
from automl.core.config import PipelineConfig
from automl.core.message import Context
from automl.models.results import EvaluationResult, ModelResult
from automl.models.task import TaskType
from automl.utils.logging import log_info, log_success


class EvaluationAgent(BaseAgent):
    """Evaluates all trained models on the held-out test set and produces a ranking."""

    name = "EvaluationAgent"

    @property
    def requires(self) -> list[str]:
        return ["trained_models", "X_test", "y_test", "task_type", "scoring_metric"]

    @property
    def produces(self) -> list[str]:
        return ["evaluation_results"]

    def __init__(self, config: PipelineConfig):
        self.config = config

    def _execute(self, context: Context) -> Context:
        trained_models: List[ModelResult] = context.get("trained_models")
        X_test = context.get("X_test")
        y_test = context.get("y_test")
        task_type: TaskType = context.get("task_type")
        feature_names = context.get("feature_names", [])

        for result in trained_models:
            y_pred = result.model.predict(X_test)

            if task_type == TaskType.CLASSIFICATION:
                result.test_metrics = self._classification_metrics(y_test, y_pred)
            else:
                result.test_metrics = self._regression_metrics(y_test, y_pred)

            # Feature importances
            result.feature_importances = self._get_feature_importances(
                result.model, feature_names
            )

        # Determine primary metric for ranking
        primary_metric = self._get_primary_metric(task_type)

        evaluation = EvaluationResult(
            task_type=task_type.value,
            primary_metric=primary_metric,
            results=trained_models,
        )

        best = evaluation.best_model_result
        log_success(
            f"Best model: {best.model_name} "
            f"({primary_metric} = {best.test_metrics.get(primary_metric, 0):.4f})"
        )

        context.set("evaluation_results", evaluation)
        return context

    def _classification_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Compute classification metrics."""
        average = "weighted" if len(np.unique(y_true)) > 2 else "binary"
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, average=average, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, average=average, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, average=average, zero_division=0)),
        }

    def _regression_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Compute regression metrics."""
        return {
            "rmse": float(root_mean_squared_error(y_true, y_pred)),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred)),
        }

    def _get_feature_importances(
        self, model: Any, feature_names: list[str]
    ) -> Dict[str, float] | None:
        """Extract feature importances from the model if available."""
        if not feature_names:
            return None

        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
            return dict(zip(feature_names, [float(v) for v in importances]))
        elif hasattr(model, "coef_"):
            coefs = np.abs(model.coef_)
            if coefs.ndim > 1:
                coefs = coefs.mean(axis=0)
            return dict(zip(feature_names, [float(v) for v in coefs]))
        return None

    def _get_primary_metric(self, task_type: TaskType) -> str:
        """Determine the primary metric for ranking models."""
        if self.config.metric:
            # Map sklearn scoring names to our metric names
            metric_map = {
                "f1_weighted": "f1",
                "accuracy": "accuracy",
                "neg_root_mean_squared_error": "rmse",
                "r2": "r2",
            }
            return metric_map.get(self.config.metric, self.config.metric)

        if task_type == TaskType.CLASSIFICATION:
            return "f1"
        else:
            return "r2"
