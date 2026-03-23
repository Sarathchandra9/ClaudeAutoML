"""Tests for individual agents."""

import numpy as np
import pandas as pd
import pytest

from automl.core.config import PipelineConfig
from automl.core.message import Context
from automl.models.task import TaskType
from automl.agents.ingestion import DataIngestionAgent
from automl.agents.eda import EDAAgent
from automl.agents.preprocessing import PreprocessingAgent
from automl.agents.feature_engineering import FeatureEngineeringAgent
from automl.agents.model_selection import ModelSelectionAgent
from automl.agents.training import TrainingAgent
from automl.agents.evaluation import EvaluationAgent


class TestDataIngestionAgent:
    def test_ingest_dataframe(self, classification_df, fast_config):
        agent = DataIngestionAgent(fast_config)
        ctx = Context()
        ctx.set("raw_dataframe", classification_df)
        ctx = agent.run(ctx)
        assert ctx.has("raw_dataframe")
        assert len(ctx.get("raw_dataframe")) > 0

    def test_missing_target(self, classification_df):
        config = PipelineConfig(target_column="nonexistent", verbose=False)
        agent = DataIngestionAgent(config)
        ctx = Context()
        ctx.set("raw_dataframe", classification_df)
        with pytest.raises(ValueError, match="not found"):
            agent.run(ctx)

    def test_no_data_source(self, fast_config):
        agent = DataIngestionAgent(fast_config)
        ctx = Context()
        with pytest.raises(ValueError, match="No data source"):
            agent.run(ctx)


class TestEDAAgent:
    def test_classification_detection(self, classification_df, fast_config):
        agent = EDAAgent(fast_config)
        ctx = Context()
        ctx.set("raw_dataframe", classification_df)
        ctx = agent.run(ctx)
        assert ctx.get("task_type") == TaskType.CLASSIFICATION
        assert ctx.has("dataset_profile")

    def test_regression_detection(self, regression_df):
        config = PipelineConfig(target_column="price", verbose=False)
        agent = EDAAgent(config)
        ctx = Context()
        ctx.set("raw_dataframe", regression_df)
        ctx = agent.run(ctx)
        assert ctx.get("task_type") == TaskType.REGRESSION

    def test_dataset_profile_fields(self, classification_df, fast_config):
        agent = EDAAgent(fast_config)
        ctx = Context()
        ctx.set("raw_dataframe", classification_df)
        ctx = agent.run(ctx)
        profile = ctx.get("dataset_profile")
        assert profile.n_rows == len(classification_df)
        assert profile.target_column == "target"
        assert len(profile.columns) == len(classification_df.columns)


class TestPreprocessingAgent:
    def test_train_test_split(self, classification_df, fast_config):
        agent_eda = EDAAgent(fast_config)
        agent_prep = PreprocessingAgent(fast_config)
        ctx = Context()
        ctx.set("raw_dataframe", classification_df)
        ctx = agent_eda.run(ctx)
        ctx = agent_prep.run(ctx)
        assert ctx.has("train_df")
        assert ctx.has("test_df")
        assert len(ctx.get("train_df")) + len(ctx.get("test_df")) == len(classification_df)

    def test_missing_values_imputed(self, classification_df, fast_config):
        agent_eda = EDAAgent(fast_config)
        agent_prep = PreprocessingAgent(fast_config)
        ctx = Context()
        ctx.set("raw_dataframe", classification_df)
        ctx = agent_eda.run(ctx)
        ctx = agent_prep.run(ctx)
        train_df = ctx.get("train_df")
        # After preprocessing, no missing values in features
        feature_cols = [c for c in train_df.columns if c != "target"]
        assert train_df[feature_cols].isna().sum().sum() == 0


class TestFeatureEngineeringAgent:
    def test_transform(self, classification_df, fast_config):
        ctx = self._run_through_fe(classification_df, fast_config)
        assert ctx.has("X_train")
        assert ctx.has("X_test")
        assert ctx.has("y_train")
        assert ctx.has("y_test")
        assert ctx.has("feature_names")
        assert ctx.has("preprocessor")

    def test_feature_dimensions(self, classification_df, fast_config):
        ctx = self._run_through_fe(classification_df, fast_config)
        X_train = ctx.get("X_train")
        y_train = ctx.get("y_train")
        assert X_train.shape[0] == len(y_train)
        assert X_train.shape[1] > 0

    def _run_through_fe(self, df, config):
        from automl.agents.ingestion import DataIngestionAgent
        ctx = Context()
        ctx.set("raw_dataframe", df)
        for AgentClass in [DataIngestionAgent, EDAAgent, PreprocessingAgent, FeatureEngineeringAgent]:
            agent = AgentClass(config)
            ctx = agent.run(ctx)
        return ctx


class TestModelSelectionAgent:
    def test_classification_candidates(self, classification_df, fast_config):
        ctx = self._run_pipeline_to(classification_df, fast_config, ModelSelectionAgent)
        candidates = ctx.get("candidate_models")
        assert len(candidates) > 0
        assert len(candidates) <= fast_config.max_models
        assert ctx.has("scoring_metric")

    def test_regression_candidates(self, regression_df):
        config = PipelineConfig(
            target_column="price", max_models=2, tuning_trials=3, cv_folds=2, verbose=False
        )
        ctx = self._run_pipeline_to(regression_df, config, ModelSelectionAgent)
        candidates = ctx.get("candidate_models")
        assert len(candidates) > 0

    def _run_pipeline_to(self, df, config, target_agent_class):
        from automl.agents.ingestion import DataIngestionAgent
        agents = [DataIngestionAgent, EDAAgent, PreprocessingAgent, FeatureEngineeringAgent, target_agent_class]
        ctx = Context()
        ctx.set("raw_dataframe", df)
        for AgentClass in agents:
            agent = AgentClass(config)
            ctx = agent.run(ctx)
        return ctx


class TestTrainingAndEvaluation:
    def test_full_training_pipeline(self, classification_df, fast_config):
        """Test training and evaluation together since they're tightly coupled."""
        from automl.agents.ingestion import DataIngestionAgent
        agents_classes = [
            DataIngestionAgent, EDAAgent, PreprocessingAgent,
            FeatureEngineeringAgent, ModelSelectionAgent, TrainingAgent, EvaluationAgent,
        ]
        ctx = Context()
        ctx.set("raw_dataframe", classification_df)
        for AgentClass in agents_classes:
            agent = AgentClass(fast_config)
            ctx = agent.run(ctx)

        # Check training results
        trained = ctx.get("trained_models")
        assert len(trained) > 0
        for m in trained:
            assert m.model is not None
            assert m.cv_score > 0

        # Check evaluation results
        evaluation = ctx.get("evaluation_results")
        assert evaluation.task_type == "classification"
        assert len(evaluation.results) > 0
        best = evaluation.best_model_result
        assert best.test_metrics.get("f1", 0) >= 0
        assert best.test_metrics.get("accuracy", 0) >= 0
