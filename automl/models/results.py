"""Model training and evaluation result data models."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict


class ModelResult(BaseModel):
    """Result from training a single model."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model_name: str
    best_params: Dict[str, Any]
    cv_score: float
    test_metrics: Dict[str, float] = {}
    training_time_seconds: float = 0.0
    feature_importances: Optional[Dict[str, float]] = None
    model: Any = None  # The fitted estimator


class EvaluationResult(BaseModel):
    """Aggregated evaluation results across all models."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    task_type: str
    primary_metric: str
    results: List[ModelResult]

    @property
    def best_model_result(self) -> ModelResult:
        """Return the ModelResult with the highest primary metric on test set."""
        return max(self.results, key=lambda r: r.test_metrics.get(self.primary_metric, 0))

    @property
    def best_model(self) -> Any:
        """Return the best fitted estimator."""
        return self.best_model_result.model

    def to_dataframe(self) -> Any:
        """Return a pandas DataFrame leaderboard."""
        import pandas as pd

        rows = []
        for r in self.results:
            row = {"model": r.model_name, "cv_score": r.cv_score, **r.test_metrics}
            rows.append(row)
        df = pd.DataFrame(rows)
        if self.primary_metric in df.columns:
            df = df.sort_values(self.primary_metric, ascending=False)
        return df.reset_index(drop=True)
