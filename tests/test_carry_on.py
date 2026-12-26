"""A page that lost its connection carries on with the statements that are left, and the abandoned run stops."""

import asyncio
import json
import re
import threading
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from codeagent import api
from codeagent.llm import LLMClient, LLMError, LLMResponse
from codeagent.verify import Verifier

TEXT = "`login` lives in `src/auth.py:1`.\n\n`login` returns None.\n\n`login` calls `sleep`."


class Judge(LLMClient):
    def __init__(self, verdict="unproven", fail_second=False):
        self.verdict, self.fail_second, self.asked = verdict, fail_second, []

    def _chat(self, messages, tools=None):
        second = "second reviewer" in messages[0]["content"]
        ids = [int(i) for i in re.findall(r'<claim id="(\d+)">', messages[1]["content"])]
        self.asked.append(ids)
        if second and self.fail_second:
            raise LLMError("gone")
        return LLMResponse(json.dumps([{"id": i, "check": "x", "verdict": self.verdict, "quote": "", "at": ""} for i in ids]))


def test_settled_statements_are_not_judged_again(index):
    first = Verifier(index, Judge()).check(TEXT)
    ids = [c.id for c in first.claims]
    assert len(ids) == 3 and not any(c.unfinished for c in first.claims)
    judge = Judge()
    rest = Verifier(index, judge)
    events = list(rest.stream(TEXT, skip=ids[:2]))
    assert [c["id"] for c in events[0]["claims"]] == ids[2:] == [c.id for c in events[-1]["_report"].claims]
    assert {i for batch in judge.asked for i in batch} == set(ids[2:])


def test_a_doubt_is_marked_until_the_second_look_is_over(index):
    events = [e for e in Verifier(index, Judge()).stream("`login` returns None.") if e["type"] == "verdict"]
    assert [e["claim"]["unfinished"] for e in events] == [True, False]
    cut = Verifier(index, Judge(fail_second=True)).check("`login` returns None.")
    assert cut.claims[0].unfinished
    assert not Verifier(index, None).check(TEXT).claims[0].unfinished  # without a model there is nothing to wait for


def test_a_stopped_client_makes_no_more_calls():
    judge = Judge()
    judge.stop = threading.Event()
    judge.stop.set()
    with pytest.raises(LLMError, match="nobody is waiting"):
        judge.chat([])
    assert judge.asked == []


def _read(run, resumed=False, upto=None, grace=0.0):
    async def go():
        got, stream = [], run.read(grace, resumed)
        async for m in stream:
            got.append(m)
            if len(got) == upto:
                await stream.aclose()
                break
        return got
    return asyncio.run(go())


def test_a_returning_page_gets_the_whole_run():
    run, there = api._join("abc")
    assert not there and api._join("abc") == (run, True) and api._join("xyz")[0] is not run
    run.put("one")
    assert _read(run, upto=1, grace=30) == ["one"]  # the connection drops
    run.put("two")
    run.put(None)
    assert not run.stop.is_set()
    assert _read(api._join("abc")[0], resumed=True)[1:] == ["one", "two"]


def test_a_run_nobody_comes_back_for_stops():
    run, _ = api._join("left")
    run.put("one")
    _read(run, upto=1, grace=0.05)
    assert run.stop.wait(5)
    fresh, there = api._join("left")
    assert fresh is not run and not there
    alone = api._join("")[0]  # without an id nobody can come back
    alone.put("one")
    _read(alone, upto=1)
    assert alone.stop.is_set() and "" not in api._RUNS
    for i in range(100):
        api._join(f"r{i}")
    assert len(api._RUNS) <= 64


def test_the_stream_takes_skip_and_run(settings, repo, monkeypatch):
    judge = Judge()
    monkeypatch.setattr(api, "get_settings", lambda: settings)
    monkeypatch.setattr(api, "_llm", lambda s: judge)
    api._CACHE.clear()
    api._HITS.clear()
    client = TestClient(api.app, base_url="http://localhost")
    body = {"source": str(repo), "text": TEXT}

    def claims(**more):
        r = client.post("/api/verify/stream", json={**body, **more})
        assert r.status_code == 200, r.text
        events = [json.loads(x[5:]) for x in r.text.splitlines() if x.startswith("data:")]
        assert events[-1]["type"] == "done"
        return [c["id"] for e in events if e["type"] == "claims" for c in e["claims"]]

    ids = claims()
    assert len(ids) == 3 and claims(skip=ids[:1]) == ids[1:] and claims(skip=ids) == []
    again = {**body, "run": "one-run-of-many-1"}
    first, asked = client.post("/api/verify/stream", json=again).text, len(judge.asked)
    second = client.post("/api/verify/stream", json=again).text
    assert '"resumed"' in second and second.endswith(first) and len(judge.asked) == asked
    for bad in ("1", "x" * 65):  # a short id could be somebody else's too
        assert client.post("/api/verify/stream", json={**body, "run": bad}).status_code == 422


def test_a_few_statements_are_judged_one_by_one(index):
    judge = Judge("supported")
    Verifier(index, judge, second_look=False).check(TEXT)
    assert [len(ids) for ids in judge.asked if ids] and all(len(ids) == 1 for ids in judge.asked)
    judge.asked.clear()
    Verifier(index, judge, second_look=False).check(TEXT + "\n\n`login` is async.\n\n`login` raises `ValueError`.")
    assert max(map(len, judge.asked)) == 4


def test_a_finished_check_is_remembered(index, settings, monkeypatch):
    monkeypatch.setattr(api, "get_settings", lambda: settings)
    monkeypatch.setattr(index, "source", replace(index.source, url="https://github.com/a/b"))
    monkeypatch.setattr(index, "source", replace(index.source, commit="abc"))
    api._DONE.clear()
    runs = []

    def ask(text="t", verdict="supported", unfinished=False, own=settings):
        def work():
            runs.append(text)
            yield {"type": "report", "report": {"claims": [{"verdict": verdict, "unfinished": unfinished}]}}
        return [e["type"] for e in api._remembered(index, own, ("verify", text), work)]

    assert ask() == ["report"] and ask() == ["remembered", "report"] and runs == ["t"]
    assert ask("other") == ["report"]
    for bad in ({"verdict": "unchecked"}, {"unfinished": True}):
        assert ask("bad", **bad) == ask("bad", **bad) == ["report"]
    visitor = settings.with_llm("openai", "their-key", "")
    assert ask(own=visitor) == ["report"]  # neither served from nor added to what is remembered
    monkeypatch.setattr(index, "source", replace(index.source, commit="def"))
    assert ask() == ["report"]  # the code may have changed
    monkeypatch.setattr(index, "source", replace(index.source, url=None))
    assert ask("local") == ask("local") == ["report"]  # a folder can change without a commit
