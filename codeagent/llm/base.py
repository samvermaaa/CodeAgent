"""
Vendor-agnostic chat interface. The agent only sees LLMClient, normalised messages and LLMResponse.

Message format (provider adapters translate it):
  {"role": "system" | "user", "content": str}
  {"role": "assistant", "content": str | None, "tool_calls": [{"id", "name", "arguments"}], "raw": <provider turn>}
  {"role": "tool", "tool_call_id": str, "name": str, "content": str}
"""

from __future__ import annotations

import itertools
import logging
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

CALL_TIMEOUT = 90.0  # seconds for one call
MAX_WAIT = 60  # seconds; providers often say how long to wait on a 429
RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, other: Usage) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens


@dataclass
class LLMResponse:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    raw: Any = None  # provider-native assistant turn, replayed verbatim on the next call


class LLMError(RuntimeError):
    pass


def clean(text: str) -> str:
    """Models sometimes send half an emoji, which no file, terminal or HTTP reply can encode."""
    return text.encode("utf-8", "replace").decode("utf-8")


def _status(exc: Exception) -> int | None:
    for attr in ("status_code", "code", "status"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    return None


class LLMClient(ABC):
    provider: str = "?"
    model: str = "?"
    max_retries: int = 5  # waits add up to a minute, the usual rate-limit window
    give_up_at: float | None = None  # time.monotonic(): no retry sleeps past this moment

    def timeout(self) -> float:
        """Seconds the next call may take."""
        left = CALL_TIMEOUT if self.give_up_at is None else self.give_up_at - time.monotonic()
        return max(1.0, min(CALL_TIMEOUT, left))

    def running_out(self, need: float = 60) -> bool:
        return self.give_up_at is not None and time.monotonic() + need > self.give_up_at

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> LLMResponse:
        """Call the provider, retrying rate limits / transient errors with exponential backoff."""
        for attempt in itertools.count():
            if self.running_out(0):
                raise LLMError("The time limit for this request was reached")
            try:
                resp = self._chat(messages, tools)
                resp.content = clean(resp.content) if resp.content else resp.content
                return resp
            except Exception as exc:  # noqa: BLE001 - provider SDKs raise many types
                status = _status(exc)
                transient = status in RETRYABLE_STATUS or type(exc).__name__ in (
                    "APIConnectionError", "APITimeoutError", "ConnectError", "ConnectTimeout", "ReadTimeout", "WriteTimeout",
                    "RemoteProtocolError", "ReadError", "ServerError")
                patient = status == 429 and self.give_up_at is not None  # a request with a deadline waits until then
                if not transient or (attempt >= self.max_retries and not patient):
                    raise LLMError(f"{self.provider} call failed: {exc}") from exc
                asked = re.search(r"retry\w*[\"': ]{1,5}(?:in |after )?(\d+)(?:\.\d+)?\s?s", str(exc), re.IGNORECASE)
                wait = min(max(min(2 ** (attempt + 1), 32), int(asked.group(1)) + 1 if asked else 0), MAX_WAIT)
                if self.give_up_at is not None and time.monotonic() + wait > self.give_up_at:
                    raise LLMError(f"{self.provider} is busy, try again in a minute: {exc}") from exc
                logger.warning("%s returned %s; retry %d/%d in %ds", self.provider, status, attempt + 1,
                               self.max_retries, wait)
                time.sleep(wait)

    @abstractmethod
    def _chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> LLMResponse: ...
