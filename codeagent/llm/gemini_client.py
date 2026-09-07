"""
Google Gemini adapter for the CodeAgent LLMClient interface.

Translates normalized messages/tools into the google-genai SDK and maps responses
back to LLMResponse so graph nodes remain provider-agnostic.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

from google import genai
from google.genai import types

from codeagent.config import Settings, get_settings
from codeagent.llm.base import LLMClient, LLMResponse, ToolCall


class GeminiClient(LLMClient):
    """Gemini-backed LLMClient using native function calling."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        if not self.settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini")
        self._client = genai.Client(api_key=self.settings.gemini_api_key)
        self._model = self.settings.gemini_model

    def _to_gemini_tools(self, tools: list[dict[str, Any]]) -> list[types.Tool]:
        declarations = []
        for tool in tools:
            declarations.append(
                types.FunctionDeclaration(
                    name=tool["name"],
                    description=tool.get("description", ""),
                    parameters=tool.get("parameters", {}),
                )
            )
        return [types.Tool(function_declarations=declarations)]

    def _to_gemini_contents(self, messages: list[dict[str, Any]]) -> list[types.Content]:
        contents: list[types.Content] = []
        for msg in messages:
            role = msg.get("role", "user")
            if role == "assistant":
                gemini_role = "model"
            elif role == "tool":
                gemini_role = "user"
            else:
                gemini_role = "user"

            parts: list[types.Part] = []
            if msg.get("content"):
                parts.append(types.Part(text=str(msg["content"])))
            if msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    parts.append(
                        types.Part(
                            function_call=types.FunctionCall(
                                name=tc["name"],
                                args=tc.get("arguments", {}),
                            )
                        )
                    )
            if msg.get("role") == "tool" and msg.get("name"):
                parts = [
                    types.Part(
                        function_response=types.FunctionResponse(
                            name=msg["name"],
                            response={"result": msg.get("content", "")},
                        )
                    )
                ]
            if parts:
                contents.append(types.Content(role=gemini_role, parts=parts))
        return contents

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        config_kwargs: dict[str, Any] = {}
        if tools:
            config_kwargs["tools"] = self._to_gemini_tools(tools)

        response = self._client.models.generate_content(
            model=self._model,
            contents=self._to_gemini_contents(messages),
            config=types.GenerateContentConfig(**config_kwargs) if config_kwargs else None,
        )

        content_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        for candidate in response.candidates or []:
            for part in candidate.content.parts or []:
                if part.text:
                    content_parts.append(part.text)
                if part.function_call:
                    fc = part.function_call
                    args = dict(fc.args) if fc.args else {}
                    tool_calls.append(
                        ToolCall(
                            id=str(uuid.uuid4()),
                            name=fc.name or "",
                            arguments=args,
                        )
                    )

        return LLMResponse(
            content="\n".join(content_parts) if content_parts else None,
            tool_calls=tool_calls,
            raw=response,
        )
