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
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

logger = logging.getLogger(__name__)

CALL_TIMEOUT = 90.0  # seconds for one call
MAX_WAIT = 60  # seconds; providers often say how long to wait on a 429
PAUSE_S, MAX_PAUSE_S = 3.0, 30.0  # after a refusal, doubling while it lasts
KNOCK_S = 1.0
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


class KeyRefused(LLMError):
    """No call with this key will work, so nothing is gained by going on."""


def clean(text: str) -> str:
    """Models sometimes send half an emoji, which no file, terminal or HTTP reply can encode."""
    return text.encode("utf-8", "replace").decode("utf-8")


class Gate:
    """One per account, shared by every call to it. Providers count refused prompts too, so waiting calls that each
    keep knocking hold their own quota at zero. After a refusal all of them stop; one tries again after a pause that
    doubles while it is refused, and the others follow a moment later."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._opens = self._slot = self._pause = 0.0

    def wait(self) -> float:
        """Seconds until this call may try; 0 means go now."""
        with self._lock:
            now = time.monotonic()
            left = max(self._opens, self._slot) - now
            if left > 0:
                return left
            if self._pause:
                self._slot = now + KNOCK_S  # time enough to hear a refusal, which comes at once
            return 0.0

    def refused(self, sent: float, asked: float = 0) -> None:
        with self._lock:
            if sent >= self._opens:  # calls sent before the last refusal say nothing new
                self._pause = min(max(PAUSE_S, self._pause * 2), MAX_PAUSE_S)
            self._opens = max(self._opens, time.monotonic() + max(self._pause, asked))

    def answered(self, sent: float) -> None:
        with self._lock:
            if sent >= self._opens:
                self._pause = 0.0


@lru_cache(maxsize=256)
def gate_for(provider: str, account: str) -> Gate:
    return Gate()


def _limits(exc: Exception) -> str:
    """What the provider says about its limits: `retry-after`, `x-ratelimit-...`."""
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    return " ".join(f"{k}={v}" for k, v in dict(headers).items() if re.search(r"retry|limit", k, re.IGNORECASE))[:300]


def _status(exc: Exception) -> int | None:
    for attr in ("status_code", "code", "status"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    return None


class LLMClient(ABC):
    provider: str = "?"
    model: str = "?"
    account: str = ""  # calls with the same key share one quota
    max_retries: int = 5  # waits add up to a minute, the usual rate-limit window
    stop: threading.Event | None = None  # set when nobody waits for the answer any more
    give_up_at: float | None = None  # time.monotonic(): no retry sleeps past this moment

    def timeout(self) -> float:
        """Seconds the next call may take."""
        left = CALL_TIMEOUT if self.give_up_at is None else self.give_up_at - time.monotonic()
        return max(1.0, min(CALL_TIMEOUT, left))

    def _still_wanted(self) -> None:
        if self.stop is not None and self.stop.is_set():
            raise LLMError("Stopped: nobody is waiting for this answer")

    def running_out(self, need: float = 60) -> bool:
        return self.give_up_at is not None and time.monotonic() + need > self.give_up_at

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> LLMResponse:
        """Call the provider, retrying rate limits / transient errors with exponential backoff."""
        gate = gate_for(self.provider, self.account)
        for attempt in itertools.count():
            self._still_wanted()
            while (left := gate.wait()) > 0:
                if self.running_out(left):
                    raise LLMError(f"{self.provider} is busy, try again in a minute")
                time.sleep(left)
                self._still_wanted()
            if self.running_out(0):
                raise LLMError("The time limit for this request was reached")
            t0 = time.monotonic()
            try:
                resp = self._chat(messages, tools)
                gate.answered(t0)
                resp.content = clean(resp.content) if resp.content else resp.content
                logger.info("%s answered in %.1f s: %d tokens in, %d out, try %d", self.provider, time.monotonic() - t0,
                            resp.usage.input_tokens, resp.usage.output_tokens, attempt + 1)
                return resp
            except Exception as exc:  # noqa: BLE001 - provider SDKs raise many types
                status = _status(exc)
                transient = status in RETRYABLE_STATUS or type(exc).__name__ in (
                    "APIConnectionError", "APITimeoutError", "ConnectError", "ConnectTimeout", "ReadTimeout", "WriteTimeout",
                    "RemoteProtocolError", "ReadError", "ServerError")
                patient = status == 429 and self.give_up_at is not None  # a request with a deadline waits until then
                if status in (401, 403) or re.search(r"api key not valid|invalid api key", str(exc), re.IGNORECASE):
                    raise KeyRefused(f"{self.provider} refused the API key. Check that it is complete and belongs to {self.provider}") from exc
                if not transient or (attempt >= self.max_retries and not patient):
                    raise LLMError(f"{self.provider} call failed: {exc}") from exc
                asked = re.search(r"retry\w*[\"': ]{1,5}(?:in |after )?(\d+)(?:\.\d+)?\s?s", str(exc), re.IGNORECASE)
                hint = int(asked.group(1)) + 1 if asked else 0
                logger.warning("%s returned %s after %.1f s, try %d: %.200s %s", self.provider, status or type(exc).__name__,
                               time.monotonic() - t0, attempt + 1, exc, _limits(exc))
                if status == 429:
                    gate.refused(t0, min(hint, MAX_WAIT))
                    continue
                wait = min(max(min(2 ** (attempt + 1), 32), hint), MAX_WAIT)
                if self.running_out(wait):
                    raise LLMError(f"{self.provider} is busy, try again in a minute: {exc}") from exc
                time.sleep(wait)

    @abstractmethod
    def _chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> LLMResponse: ...
