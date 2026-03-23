"""Integration tests for the full AutoML pipeline."""

import os
import pytest
import pandas as pd
import numpy as np

from automl.pipeline import AutoMLPipeline


class TestAutoMLPipelineClassification:
    def test_fit_with_dataframe(self, classification_df):
        pipeline = AutoMLPipeline(
            target="target",
            max_models=2,
            tuning_trials=3,
            cv_folds=2,
            verbose=False,
            output_dir="/tmp/automl_test_cls",
        )
        pipeline.fit(classification_df)

        assert pipeline.best_model is not None
        assert pipeline.best_model_name is not None
        assert isinstance(pipeline.leaderboard, pd.DataFrame)
        assert len(pipeline.leaderboard) > 0

    def test_predict(self, classification_df):
        pipeline = AutoMLPipeline(
            target="target",
            max_models=2,
            tuning_trials=3,
            cv_folds=2,
            verbose=False,
            output_dir="/tmp/automl_test_cls_pred",
        )
        pipeline.fit(classification_df)

        # Predict on a small subset
        X_new = classification_df.drop(columns=["target"]).head(5)
        predictions = pipeline.predict(X_new)
        assert len(predictions) == 5

    def test_report_generated(self, classification_df):
        output_dir = "/tmp/automl_test_cls_report"
        pipeline = AutoMLPipeline(
            target="target",
            max_models=2,
            tuning_trials=3,
            cv_folds=2,
            verbose=False,
            output_dir=output_dir,
        )
        pipeline.fit(classification_df)

        assert pipeline.report_path is not None
        assert os.path.exists(pipeline.report_path)


class TestAutoMLPipelineRegression:
    def test_fit_regression(self, regression_df):
        pipeline = AutoMLPipeline(
            target="price",
            max_models=2,
            tuning_trials=3,
            cv_folds=2,
            verbose=False,
            output_dir="/tmp/automl_test_reg",
        )
        pipeline.fit(regression_df)

        assert pipeline.best_model is not None
        leaderboard = pipeline.leaderboard
        assert "r2" in leaderboard.columns
        assert "rmse" in leaderboard.columns

    def test_fit_from_file(self):
        fixture_path = os.path.join(
            os.path.dirname(__file__), "..", "fixtures", "housing_sample.csv"
        )
        if not os.path.exists(fixture_path):
            pytest.skip("Housing fixture not found")

        pipeline = AutoMLPipeline(
            target="price",
            max_models=2,
            tuning_trials=3,
            cv_folds=2,
            verbose=False,
            output_dir="/tmp/automl_test_reg_file",
        )
        pipeline.fit(fixture_path)
        assert pipeline.best_model is not None


class TestAutoMLPipelineErrors:
    def test_predict_before_fit(self):
        pipeline = AutoMLPipeline(target="y")
        with pytest.raises(RuntimeError, match="not been fitted"):
            pipeline.predict(pd.DataFrame({"x": [1]}))

    def test_invalid_data_type(self):
        pipeline = AutoMLPipeline(target="y")
        with pytest.raises(TypeError):
            pipeline.fit(12345)
