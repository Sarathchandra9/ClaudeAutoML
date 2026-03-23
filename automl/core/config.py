"""Pipeline configuration using Pydantic."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class PipelineConfig(BaseModel):
    """Configuration for the AutoML pipeline.

    All settings have sensible defaults. Only ``target_column`` is required.
    """

    target_column: str = Field(..., description="Name of the target column")
    task_type: Optional[str] = Field(
        None, description="'classification' or 'regression'. Auto-detected if None."
    )
    test_size: float = Field(0.2, ge=0.05, le=0.5, description="Fraction of data for testing")
    random_state: int = Field(42, description="Random seed for reproducibility")
    max_models: int = Field(5, ge=1, le=20, description="Maximum number of models to train")
    tuning_trials: int = Field(20, ge=1, description="Number of hyperparameter search iterations")
    cv_folds: int = Field(5, ge=2, le=10, description="Cross-validation folds")
    metric: Optional[str] = Field(
        None, description="Scoring metric. Auto-selected if None."
    )
    output_dir: str = Field("./automl_output", description="Directory for reports and artifacts")
    enable_feature_engineering: bool = Field(True, description="Enable automatic feature engineering")
    missing_threshold: float = Field(
        0.5, ge=0.0, le=1.0, description="Drop columns with missing fraction above this"
    )
    verbose: bool = Field(True, description="Enable verbose console output")
