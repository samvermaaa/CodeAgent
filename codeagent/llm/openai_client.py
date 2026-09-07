"""
OpenAI adapter for the CodeAgent LLMClient interface.

Implements the same LLMClient.chat contract as GeminiClient so the graph can
switch providers via LLM_PROVIDER without code changes.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from openai import APIStatusError, OpenAI

logger = logging.getLogger(__name__)

from codeagent.config import Settings, get_settings
from codeagent.llm.base import LLMClient, LLMResponse, ToolCall


class OpenAIClient(LLMClient):
    """OpenAI-compatible LLMClient (OpenAI, NVIDIA NIM, or other OpenAI API proxies)."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        if not self.settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        client_kwargs: dict[str, str] = {"api_key": self.settings.openai_api_key}
        if self.settings.openai_base_url:
            client_kwargs["base_url"] = self.settings.openai_base_url
        self._client = OpenAI(**client_kwargs)
        self._model = self.settings.openai_model

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        openai_messages = []
        for msg in messages:
            entry: dict[str, Any] = {"role": msg["role"], "content": msg.get("content", "")}
            if msg.get("tool_calls"):
                entry["tool_calls"] = [
                    {
                        "id": tc.get("id", "call_0"),
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc.get("arguments", {})),
                        },
                    }
                    for tc in msg["tool_calls"]
                ]
            if msg.get("role") == "tool":
                entry["tool_call_id"] = msg.get("tool_call_id", "call_0")
            openai_messages.append(entry)

        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": openai_messages,
        }
        if tools:
            kwargs["tools"] = [{"type": "function", "function": t} for t in tools]

        max_attempts = 5
        base_delay = 5
        for attempt in range(max_attempts):
            try:
                response = self._client.chat.completions.create(**kwargs)
                break
            except APIStatusError as exc:
                if exc.status_code in (429, 503) and attempt < max_attempts - 1:
                    wait = base_delay * (2 ** attempt)
                    logger.warning(
                        "OpenAI API %s, retry %d/%d in %ds",
                        exc.status_code,
                        attempt + 1,
                        max_attempts,
                        wait,
                    )
                    time.sleep(wait)
                    continue
                raise
        choice = response.choices[0].message

        tool_calls: list[ToolCall] = []
        if choice.tool_calls:
            for tc in choice.tool_calls:
                args = json.loads(tc.function.arguments or "{}")
                tool_calls.append(
                    ToolCall(id=tc.id, name=tc.function.name, arguments=args)
                )

        return LLMResponse(
            content=choice.content,
            tool_calls=tool_calls,
            raw=response,
        )
