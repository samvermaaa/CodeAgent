"""OpenAI and any OpenAI-compatible endpoint (NVIDIA NIM, Groq, Together, vLLM, Ollama...)."""

from __future__ import annotations

import copy
import json
from typing import Any

from codeagent.llm.base import LLMClient, LLMResponse, ToolCall, Usage


def to_openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for m in messages:
        if m["role"] == "assistant":
            entry: dict[str, Any] = {"role": "assistant", "content": m.get("content") or None}
            if m.get("tool_calls"):
                entry["tool_calls"] = [{"id": tc["id"], "type": "function", "function": {
                    "name": tc["name"], "arguments": json.dumps(tc["arguments"])}} for tc in m["tool_calls"]]
            out.append(entry)
        elif m["role"] == "tool":
            out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


class OpenAIClient(LLMClient):
    provider = "openai"

    def __init__(self, api_key: str, model: str, base_url: str | None = None,
                 check_params: dict[str, Any] | None = None) -> None:
        from openai import OpenAI

        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for LLM_PROVIDER=openai")
        self._client = OpenAI(api_key=api_key, base_url=base_url, max_retries=0)
        self.model, self.account = model, api_key
        self._check_params, self._extra = check_params or {}, {}

    def for_checking(self) -> OpenAIClient:
        if not self._check_params:
            return self
        other = copy.copy(self)
        other._extra = self._check_params
        other.call_timeout = 45.0  # these answers take seconds: a call that hangs should not hold its statements for 90
        return other

    def _chat(self, messages, tools):
        kwargs: dict[str, Any] = {"model": self.model, "messages": to_openai_messages(messages),
                                  "timeout": self.timeout()}
        if self._extra:
            kwargs["extra_body"] = self._extra
        if tools:
            kwargs["tools"] = [{"type": "function", "function": t} for t in tools]
        resp = self._client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        calls = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append(ToolCall(tc.id, tc.function.name, args if isinstance(args, dict) else {}))
        u = resp.usage
        return LLMResponse(msg.content, calls, Usage(getattr(u, "prompt_tokens", 0) or 0,
                                                     getattr(u, "completion_tokens", 0) or 0))
