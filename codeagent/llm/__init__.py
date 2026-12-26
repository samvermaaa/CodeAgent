"""LLM client factory."""

from __future__ import annotations

from codeagent.config import Settings
from codeagent.llm.base import KeyRefused, LLMClient, LLMError, LLMResponse, ToolCall, Usage

__all__ = ["KeyRefused", "LLMClient", "LLMError", "LLMResponse", "ToolCall", "Usage", "create_llm", "ScriptedLLM"]


def create_llm(settings: Settings) -> LLMClient:
    provider = settings.llm_provider
    if provider == "gemini":
        from codeagent.llm.gemini_client import GeminiClient

        return GeminiClient(settings.gemini_api_key, settings.model)
    if provider == "openai":
        from codeagent.llm.openai_client import OpenAIClient

        return OpenAIClient(settings.openai_api_key, settings.model, settings.openai_base_url)
    if provider == "anthropic":
        from codeagent.llm.anthropic_client import AnthropicClient

        return AnthropicClient(settings.anthropic_api_key, settings.model)
    raise ValueError(f"Unsupported LLM_PROVIDER {provider!r} (use gemini, openai or anthropic)")


class ScriptedLLM(LLMClient):
    """Deterministic stand-in for tests and offline demos: returns queued responses in order."""

    provider = "scripted"
    model = "scripted"

    def __init__(self, responses: list[LLMResponse]) -> None:
        self.responses = list(responses)
        self.calls: list[list[dict]] = []

    def _chat(self, messages, tools):
        self.calls.append([dict(m) for m in messages])
        if not self.responses:
            return LLMResponse("(no more scripted responses)")
        return self.responses.pop(0)
