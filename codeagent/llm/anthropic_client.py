"""Anthropic Claude via the Messages API (install the `anthropic` extra)."""

from __future__ import annotations

from typing import Any

from codeagent.llm.base import LLMClient, LLMResponse, ToolCall, Usage


def to_anthropic(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    out: list[dict[str, Any]] = []
    for m in messages:
        if m["role"] == "system":
            continue
        if m["role"] == "assistant" and m.get("raw") and m.get("tool_calls"):
            out.append({"role": "assistant", "content": m["raw"]})  # with its thinking blocks, unchanged and in order
        elif m["role"] == "assistant":
            blocks: list[dict[str, Any]] = [{"type": "text", "text": m["content"]}] if m.get("content") else []
            blocks += [{"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": tc["arguments"]}
                       for tc in m.get("tool_calls") or []]
            out.append({"role": "assistant", "content": blocks})
        elif m["role"] == "tool":
            block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list) and \
                    out[-1]["content"] and out[-1]["content"][0].get("type") == "tool_result":
                out[-1]["content"].append(block)  # all results for one assistant turn share a user turn
            else:
                out.append({"role": "user", "content": [block]})
        else:
            out.append({"role": "user", "content": m["content"]})
    return system, out


class AnthropicClient(LLMClient):
    provider = "anthropic"

    def __init__(self, api_key: str, model: str) -> None:
        import anthropic

        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY is required for LLM_PROVIDER=anthropic")
        self._client = anthropic.Anthropic(api_key=api_key, max_retries=0)
        self.model, self.account = model, api_key

    def _chat(self, messages, tools):
        from codeagent.tools import SCHEMAS

        system, msgs = to_anthropic(messages)
        kwargs: dict[str, Any] = {"model": self.model, "max_tokens": 8192, "messages": msgs,
                                  "timeout": self.timeout()}
        if system:
            kwargs["system"] = system
        if not tools and any(m.get("tool_calls") for m in messages):  # earlier calls need their definitions
            tools, kwargs["tool_choice"] = SCHEMAS, {"type": "none"}
        if tools:
            kwargs["tools"] = [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
                               for t in tools]
        resp = self._client.messages.create(**kwargs)
        texts = [b.text for b in resp.content if b.type == "text"]
        calls = [ToolCall(b.id, b.name, dict(b.input or {})) for b in resp.content if b.type == "tool_use"]
        return LLMResponse("\n".join(texts) or None, calls,
                           Usage(resp.usage.input_tokens, resp.usage.output_tokens), raw=resp.content)
