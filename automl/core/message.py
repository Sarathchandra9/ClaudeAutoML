"""Context and messaging primitives for inter-agent communication."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class AgentStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class AgentMessage:
    """A log entry from an agent's execution."""

    agent_name: str
    status: AgentStatus
    summary: str
    details: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass
class Context:
    """Shared mutable state flowing through the agent pipeline.

    Each agent reads from and writes to this context.
    The ``data`` dict holds arbitrary keyed results.
    The ``messages`` list is an append-only audit trail.
    """

    data: dict[str, Any] = field(default_factory=dict)
    messages: list[AgentMessage] = field(default_factory=list)

    def set(self, key: str, value: Any) -> None:
        """Store a value in the shared context."""
        self.data[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        """Retrieve a value from the shared context."""
        return self.data.get(key, default)

    def log(self, message: AgentMessage) -> None:
        """Append an audit message."""
        self.messages.append(message)

    def has(self, key: str) -> bool:
        """Check if a key exists in the context."""
        return key in self.data
