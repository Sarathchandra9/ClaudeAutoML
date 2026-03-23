"""Orchestrator Agent — coordinates the pipeline by running agents in sequence."""

from __future__ import annotations

from automl.core.agent import BaseAgent
from automl.core.config import PipelineConfig
from automl.core.message import Context
from automl.utils.logging import log_agent_start, log_agent_complete, log_info, print_panel


class OrchestratorAgent(BaseAgent):
    """Coordinates the full AutoML pipeline by sequencing specialized agents."""

    name = "OrchestratorAgent"

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.agents: list[BaseAgent] = self._build_pipeline(config)

    def _build_pipeline(self, config: PipelineConfig) -> list[BaseAgent]:
        """Construct the agent sequence based on configuration."""
        from automl.agents.ingestion import DataIngestionAgent
        from automl.agents.eda import EDAAgent
        from automl.agents.preprocessing import PreprocessingAgent
        from automl.agents.feature_engineering import FeatureEngineeringAgent
        from automl.agents.model_selection import ModelSelectionAgent
        from automl.agents.training import TrainingAgent
        from automl.agents.evaluation import EvaluationAgent
        from automl.agents.reporting import ReportingAgent

        agents = [
            DataIngestionAgent(config),
            EDAAgent(config),
            PreprocessingAgent(config),
            FeatureEngineeringAgent(config),
            ModelSelectionAgent(config),
            TrainingAgent(config),
            EvaluationAgent(config),
            ReportingAgent(config),
        ]
        return agents

    def _execute(self, context: Context) -> Context:
        if self.config.verbose:
            print_panel(
                "ClaudeAutoML Pipeline",
                f"Target: {self.config.target_column}\n"
                f"Task: {self.config.task_type or 'auto-detect'}\n"
                f"Max Models: {self.config.max_models}\n"
                f"CV Folds: {self.config.cv_folds}",
            )

        for agent in self.agents:
            if self.config.verbose:
                log_agent_start(agent.name)
            context = agent.run(context)
            if self.config.verbose:
                log_agent_complete(agent.name)

        if self.config.verbose:
            log_info("Pipeline completed successfully!")

        return context
