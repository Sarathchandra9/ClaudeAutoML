"""Shared test fixtures."""

import numpy as np
import pandas as pd
import pytest

from automl.core.config import PipelineConfig
from automl.core.message import Context


@pytest.fixture
def classification_df():
    """Small classification DataFrame with mixed types and some missing values."""
    np.random.seed(42)
    n = 100
    df = pd.DataFrame({
        "age": np.random.randint(18, 80, n).astype(float),
        "income": np.random.normal(50000, 15000, n),
        "score": np.random.uniform(0, 100, n),
        "city": np.random.choice(["New York", "London", "Tokyo", "Paris"], n),
        "gender": np.random.choice(["M", "F"], n),
        "target": np.random.choice([0, 1], n, p=[0.6, 0.4]),
    })
    # Inject some missing values
    df.loc[0:4, "age"] = np.nan
    df.loc[10:12, "city"] = np.nan
    return df


@pytest.fixture
def regression_df():
    """Small regression DataFrame."""
    np.random.seed(42)
    n = 100
    area = np.random.uniform(1000, 10000, n)
    bedrooms = np.random.randint(1, 6, n)
    df = pd.DataFrame({
        "area": area,
        "bedrooms": bedrooms.astype(float),
        "bathrooms": np.random.randint(1, 4, n).astype(float),
        "location": np.random.choice(["urban", "suburban", "rural"], n),
        "price": area * 500 + bedrooms * 10000 + np.random.normal(0, 50000, n),
    })
    # Some missing values
    df.loc[0:2, "bedrooms"] = np.nan
    return df


@pytest.fixture
def fast_config():
    """PipelineConfig with minimal settings for fast testing."""
    return PipelineConfig(
        target_column="target",
        max_models=2,
        tuning_trials=3,
        cv_folds=2,
        verbose=False,
        output_dir="/tmp/automl_test_output",
    )


@pytest.fixture
def regression_config():
    """PipelineConfig for regression testing."""
    return PipelineConfig(
        target_column="price",
        max_models=2,
        tuning_trials=3,
        cv_folds=2,
        verbose=False,
        output_dir="/tmp/automl_test_output",
    )
