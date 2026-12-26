"""Google Gemini via the google-genai SDK, with native function calling."""

from __future__ import annotations

import json
import uuid
from typing import Any

from codeagent.llm.base import LLMClient, LLMResponse, ToolCall, Usage


class GeminiClient(LLMClient):
    provider = "gemini"

    def __init__(self, api_key: str, model: str) -> None:
        from google import genai

        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for LLM_PROVIDER=gemini")
        self._client = genai.Client(api_key=api_key)
        self.model, self.account = model, api_key

    def _contents(self, messages: list[dict[str, Any]]):
        from google.genai import types

        contents: list[types.Content] = []
        for m in messages:
            if m["role"] == "system":
                continue
            if m["role"] == "assistant":
                if m.get("raw") is not None:  # replay the exact turn (keeps thought signatures)
                    contents.append(m["raw"])
                    continue
                parts = [types.Part(text=m["content"])] if m.get("content") else []
                parts += [types.Part(function_call=types.FunctionCall(name=tc["name"], args=tc["arguments"]))
                          for tc in m.get("tool_calls") or []]
                contents.append(types.Content(role="model", parts=parts))
            elif m["role"] == "tool":
                part = types.Part(function_response=types.FunctionResponse(
                    name=m["name"], response=_as_object(m["content"])))
                if contents and contents[-1].role == "user" and contents[-1].parts and \
                        contents[-1].parts[0].function_response is not None:
                    contents[-1].parts.append(part)  # parallel calls answer in one turn
                else:
                    contents.append(types.Content(role="user", parts=[part]))
            else:
                contents.append(types.Content(role="user", parts=[types.Part(text=m["content"])]))
        return contents

    def _chat(self, messages, tools):
        from google.genai import types

        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system") or None
        config = types.GenerateContentConfig(
            system_instruction=system,
            http_options=types.HttpOptions(timeout=int(self.timeout() * 1000)),
            tools=[types.Tool(function_declarations=[types.FunctionDeclaration(
                name=t["name"], description=t["description"], parameters=t["parameters"]) for t in tools])]
            if tools else None,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        resp = self._client.models.generate_content(model=self.model, contents=self._contents(messages), config=config)
        cand = (resp.candidates or [None])[0]
        texts, calls = [], []
        raw = cand.content if cand is not None else None
        for part in (raw.parts if raw is not None and raw.parts else []):
            if part.text and not getattr(part, "thought", False):
                texts.append(part.text)
            if part.function_call:
                fc = part.function_call
                calls.append(ToolCall(fc.id or uuid.uuid4().hex[:12], fc.name or "", dict(fc.args or {})))
        meta = resp.usage_metadata
        usage = Usage(getattr(meta, "prompt_token_count", 0) or 0,
                      (getattr(meta, "candidates_token_count", 0) or 0) + (getattr(meta, "thoughts_token_count", 0) or 0))
        return LLMResponse("\n".join(texts) or None, calls, usage, raw)


def _as_object(content: str) -> dict:
    try:
        value = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return {"result": content}
    return value if isinstance(value, dict) else {"result": value}
