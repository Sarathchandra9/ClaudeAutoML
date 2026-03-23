"""Tests for core framework components."""

import pytest

from automl.core.config import PipelineConfig
from automl.core.message import AgentMessage, AgentStatus, Context


class TestContext:
    def test_set_and_get(self):
        ctx = Context()
        ctx.set("key", "value")
        assert ctx.get("key") == "value"

    def test_get_default(self):
        ctx = Context()
        assert ctx.get("missing") is None
        assert ctx.get("missing", 42) == 42

    def test_has(self):
        ctx = Context()
        assert not ctx.has("key")
        ctx.set("key", "value")
        assert ctx.has("key")

    def test_log(self):
        ctx = Context()
        msg = AgentMessage(
            agent_name="test",
            status=AgentStatus.COMPLETED,
            summary="test completed",
        )
        ctx.log(msg)
        assert len(ctx.messages) == 1
        assert ctx.messages[0].agent_name == "test"


class TestAgentStatus:
    def test_enum_values(self):
        assert AgentStatus.PENDING == "pending"
        assert AgentStatus.RUNNING == "running"
        assert AgentStatus.COMPLETED == "completed"
        assert AgentStatus.FAILED == "failed"
        assert AgentStatus.SKIPPED == "skipped"


class TestPipelineConfig:
    def test_defaults(self):
        config = PipelineConfig(target_column="y")
        assert config.test_size == 0.2
        assert config.random_state == 42
        assert config.max_models == 5
        assert config.cv_folds == 5
        assert config.verbose is True

    def test_custom_values(self):
        config = PipelineConfig(
            target_column="price",
            task_type="regression",
            max_models=3,
            cv_folds=3,
        )
        assert config.target_column == "price"
        assert config.task_type == "regression"
        assert config.max_models == 3

    def test_validation(self):
        with pytest.raises(Exception):
            PipelineConfig(target_column="y", test_size=0.99)
