"""Abstract base class for typed message-passing agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import UTC, datetime
from typing import Any

from disaster_system.models import AgentMessage


class BaseAgent(ABC):
    """Single-responsibility agent communicating via typed AgentMessage envelopes."""

    name: str = "BaseAgent"

    def make_response(
        self,
        request: AgentMessage,
        payload: dict[str, Any],
    ) -> AgentMessage:
        """Create a typed response message correlated to the incoming request."""
        return AgentMessage(
            correlation_id=request.correlation_id,
            sender=self.name,
            recipient=request.sender,
            message_type="response",
            timestamp=datetime.now(UTC),
            payload=payload,
        )

    @abstractmethod
    def handle(self, message: AgentMessage) -> AgentMessage:
        """Execute this agent's single responsibility on the request payload."""
