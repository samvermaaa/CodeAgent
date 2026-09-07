"""
Vendor-agnostic LLM client interface for CodeAgent.

The LangGraph nodes depend only on LLMClient, never on provider-specific SDK types.
Concrete adapters (Gemini, OpenAI) implement native function calling behind this interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    """Normalized tool invocation from any LLM provider."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    """Normalized LLM response consumed by graph nodes."""

    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: Any = None


class LLMClient(ABC):
    """Abstract chat client with optional tool/function calling."""

    @abstractmethod
    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        """Send messages and optional tool schemas; return normalized response."""
