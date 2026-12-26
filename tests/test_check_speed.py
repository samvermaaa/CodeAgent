"""Claim checks must finish within a request: thinking is limited, and only there."""

from types import SimpleNamespace

import pytest

from codeagent.config import Settings
from codeagent.llm import LLMClient, LLMError, LLMResponse, create_llm
from codeagent.llm.base import Gate, gate_for


def _client(settings, sent):
    llm = create_llm(settings)

    def create(**kwargs):
        sent.append(kwargs)
        return SimpleNamespace(usage=None, choices=[SimpleNamespace(message=SimpleNamespace(content="[]", tool_calls=None))])

    llm._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return llm


def test_check_params_go_to_checks_only():
    pytest.importorskip("openai")
    sent = []
    low = {"reasoning_effort": "low"}
    s = Settings(llm_provider="openai", openai_api_key="k", llm_model="m", check_params=low)
    llm = _client(s, sent)
    llm.give_up_at = None
    llm.chat([])
    llm.for_checking().chat([])
    assert "extra_body" not in sent[0] and sent[1]["extra_body"] == low
    assert sent[1]["timeout"] < sent[0]["timeout"]
    own = _client(s.with_llm("openai", "visitor", "gpt-4o-mini"), sent)  # another model may refuse unknown fields
    own.for_checking().chat([])
    assert "extra_body" not in sent[2]


def test_check_params_must_be_an_object(monkeypatch):
    monkeypatch.setenv("LLM_CHECK_PARAMS", '{"a": 1}')
    assert Settings.from_env().check_params == {"a": 1}
    monkeypatch.setenv("LLM_CHECK_PARAMS", "low")
    with pytest.raises(SystemExit, match="LLM_CHECK_PARAMS"):
        Settings.from_env()


class Clock:
    def __init__(self, monkeypatch):
        self.now = 1000.0
        monkeypatch.setattr("codeagent.llm.base.time.monotonic", lambda: self.now)
        monkeypatch.setattr("codeagent.llm.base.time.sleep", self.sleep)

    def sleep(self, s):
        self.now += s


def test_after_a_refusal_all_calls_stop_and_one_tries_first(monkeypatch):
    clock, gate = Clock(monkeypatch), Gate()
    assert [gate.wait() for _ in range(5)] == [0] * 5  # open: no queue at all
    for _ in range(3):
        gate.refused(clock.now)  # three calls refused together are one refusal
    assert gate.wait() == 3
    clock.sleep(3)
    assert gate.wait() == 0 and gate.wait() == 1  # one goes, the next holds back until a refusal would have come
    gate.refused(clock.now)
    assert gate.wait() == 6
    for _ in range(9):
        clock.sleep(gate.wait())
        gate.refused(clock.now)
    assert gate.wait() == 30  # never silent for longer than this
    clock.sleep(30)
    gate.answered(clock.now)
    assert [gate.wait() for _ in range(3)] == [0] * 3


def test_a_late_answer_does_not_reopen_the_gate(monkeypatch):
    clock, gate = Clock(monkeypatch), Gate()
    sent = clock.now
    clock.sleep(10)
    gate.refused(clock.now)
    gate.answered(sent)  # sent long before the refusal
    clock.sleep(3)
    assert gate.wait() == 0 and gate.wait() > 0


def test_a_busy_endpoint_is_knocked_on_a_few_times_only(monkeypatch):
    clock, tries = Clock(monkeypatch), []

    class Busy(LLMClient):
        def _chat(self, messages, tools=None):
            tries.append(clock.now)
            if clock.now < 1060:
                exc = RuntimeError("Error code: 429")
                exc.status_code = 429
                raise exc
            return LLMResponse("ok")

    llm = Busy()
    llm.give_up_at = clock.now + 240
    assert llm.chat([]).content == "ok" and len(tries) == 6 and clock.now == 1075
    clock.now, llm.give_up_at = 900.0, 910.0
    gate_for.cache_clear()
    with pytest.raises(LLMError, match="busy"):
        llm.chat([])
    assert clock.now <= 910
