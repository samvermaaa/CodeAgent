"""
LLM client factory for CodeAgent.

Selects GeminiClient or OpenAIClient based on LLM_PROVIDER config.
"""

from __future__ import annotations

from codeagent.config import Settings, get_settings
from codeagent.llm.base import LLMClient
from codeagent.llm.gemini_client import GeminiClient
from codeagent.llm.openai_client import OpenAIClient


def create_llm_client(settings: Settings | None = None) -> LLMClient:
    """Instantiate the configured LLM client adapter."""
    settings = settings or get_settings()
    if settings.llm_provider == "openai":
        return OpenAIClient(settings)
    if settings.llm_provider == "gemini":
        return GeminiClient(settings)
    raise ValueError(f"Unsupported LLM_PROVIDER: {settings.llm_provider}")
