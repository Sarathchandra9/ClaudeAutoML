"""AutoMLPipeline — the primary user-facing API."""

from __future__ import annotations

from typing import Any, Optional, Union

import numpy as np
import pandas as pd

from automl.core.config import PipelineConfig
from automl.core.message import Context
from automl.core.orchestrator import OrchestratorAgent
from automl.models.results import EvaluationResult


class AutoMLPipeline:
    """Primary user-facing class for automated machine learning.

    Usage::

        pipeline = AutoMLPipeline(target="price")
        pipeline.fit("housing.csv")

        print(pipeline.leaderboard)
        predictions = pipeline.predict(new_data)
    """

    def __init__(self, target: str, **kwargs: Any):
        """Initialize the AutoML pipeline.

        Args:
            target: Name of the target column.
            **kwargs: Additional configuration options passed to PipelineConfig.
        """
        self.config = PipelineConfig(target_column=target, **kwargs)
        self.orchestrator = OrchestratorAgent(self.config)
        self.context: Optional[Context] = None

    def fit(self, data: Union[str, pd.DataFrame]) -> "AutoMLPipeline":
        """Run the full AutoML pipeline.

        Args:
            data: File path (CSV, Excel, Parquet) or a pandas DataFrame.

        Returns:
            self, for method chaining.
        """
        ctx = Context()
        if isinstance(data, str):
            ctx.set("data_path", data)
        elif isinstance(data, pd.DataFrame):
            ctx.set("raw_dataframe", data)
        else:
            raise TypeError(f"Expected str or DataFrame, got {type(data)}")

        self.context = self.orchestrator.run(ctx)
        return self

    @property
    def results(self) -> EvaluationResult:
        """Get the evaluation results."""
        self._check_fitted()
        return self.context.get("evaluation_results")

    @property
    def best_model(self) -> Any:
        """Get the best fitted model estimator."""
        return self.results.best_model

    @property
    def best_model_name(self) -> str:
        """Get the name of the best model."""
        return self.results.best_model_result.model_name

    @property
    def leaderboard(self) -> pd.DataFrame:
        """Get a DataFrame leaderboard of all models."""
        return self.results.to_dataframe()

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions using the best model.

        Args:
            X: Feature DataFrame (same columns as training data, excluding target).

        Returns:
            Predictions as a numpy array.
        """
        self._check_fitted()
        preprocessor = self.context.get("preprocessor")
        label_encoder = self.context.get("label_encoder")

        # Impute missing values before transforming (same logic as preprocessing)
        X = X.copy()
        for col in X.columns:
            if X[col].isna().any():
                if pd.api.types.is_numeric_dtype(X[col]):
                    fill_val = X[col].median()
                    if pd.isna(fill_val):
                        fill_val = 0
                    X[col] = X[col].fillna(fill_val)
                else:
                    mode_val = X[col].mode()
                    X[col] = X[col].fillna(mode_val.iloc[0] if not mode_val.empty else "unknown")

        X_transformed = preprocessor.transform(X)
        predictions = self.best_model.predict(X_transformed)

        # Decode labels if they were encoded
        if label_encoder is not None:
            predictions = label_encoder.inverse_transform(predictions.astype(int))

        return predictions

    def get_feature_importances(self) -> Optional[dict[str, float]]:
        """Get feature importances from the best model."""
        self._check_fitted()
        return self.results.best_model_result.feature_importances

    @property
    def report_path(self) -> Optional[str]:
        """Get the path to the generated report."""
        self._check_fitted()
        return self.context.get("report_path")

    def _check_fitted(self) -> None:
        """Ensure the pipeline has been fitted."""
        if self.context is None:
            raise RuntimeError("Pipeline has not been fitted. Call .fit() first.")
