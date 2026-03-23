"""Base agent abstract class defining the contract for all pipeline agents."""

from __future__ import annotations

from abc import ABC, abstractmethod

from automl.core.message import AgentMessage, AgentStatus, Context


class BaseAgent(ABC):
    """Abstract base for all pipeline agents.

    Subclasses implement ``_execute`` with their domain logic.
    The ``run`` method wraps execution with validation and status logging.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique agent identifier."""
        ...

    @property
    def requires(self) -> list[str]:
        """Context keys this agent reads from."""
        return []

    @property
    def produces(self) -> list[str]:
        """Context keys this agent writes to."""
        return []

    def run(self, context: Context) -> Context:
        """Execute agent logic with status tracking and input validation."""
        context.log(
            AgentMessage(
                agent_name=self.name,
                status=AgentStatus.RUNNING,
                summary=f"{self.name} started",
            )
        )
        try:
            self._validate_inputs(context)
            context = self._execute(context)
            context.log(
                AgentMessage(
                    agent_name=self.name,
                    status=AgentStatus.COMPLETED,
                    summary=f"{self.name} completed",
                )
            )
        except Exception as e:
            context.log(
                AgentMessage(
                    agent_name=self.name,
                    status=AgentStatus.FAILED,
                    summary=f"{self.name} failed: {e}",
                )
            )
            raise
        return context

    @abstractmethod
    def _execute(self, context: Context) -> Context:
        """Agent-specific logic. Subclasses implement this."""
        ...

    def _validate_inputs(self, context: Context) -> None:
        """Ensure all required context keys are present."""
        missing = [k for k in self.requires if context.get(k) is None]
        if missing:
            raise ValueError(f"{self.name} missing required context keys: {missing}")
