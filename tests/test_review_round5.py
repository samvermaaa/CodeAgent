"""Defects from the fifth review round."""

import asyncio
import json
import threading
import time

import pytest

from codeagent import api, sources
from codeagent import index as I
from codeagent import verify as V
from codeagent.claims import extract_claims, parse_citations
from codeagent.config import get_settings
from codeagent.index import build_index
from codeagent.llm.base import LLMClient, LLMResponse
from codeagent.sources import open_source
from tests.conftest import HashEmbedder
from tests.test_review_cache import checkouts, upstream  # noqa: F401 - fixture


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    root = tmp_path_factory.mktemp("r5")
    (root / "auth.py").write_text("def login(user):\n    if not user:\n        return 400\n    return 200\n")
    (root / "a.weird").write_text("x = 1\n")
    return build_index(open_source(str(root), get_settings()), get_settings(), embedder=HashEmbedder())


def test_a_stream_stops_working_when_the_reader_leaves():
    made = []

    def events():
        for i in range(200):
            made.append(i)
            time.sleep(0.01)
            yield {"type": "verdict", "n": i}

    async def read_one_then_leave():
        body = api._stream(events).body_iterator
        first = await body.__anext__()
        await body.aclose()
        return first

    assert '"n": 0' in asyncio.run(read_one_then_leave())
    time.sleep(0.3)
    assert len(made) < 10


def test_closing_a_check_cancels_what_has_not_started(repo, monkeypatch):
    monkeypatch.setattr(V, "WORKERS", 2)
    calls, go = [], threading.Event()

    class Gated(LLMClient):
        def _chat(self, messages, tools=None):
            calls.append(1)
            if "case 0." not in messages[1]["content"]:
                go.wait(10)  # everything but the first batch hangs until the reader is gone
            return LLMResponse("[]")

    stream = V.Verifier(repo, Gated()).stream("\n".join(f"- `login` returns {i} for case {i}." for i in range(60)))
    while next(stream)["type"] != "verdict":
        pass
    stream.close()
    go.set()
    time.sleep(0.5)
    assert len(calls) <= 8  # three batches, each with one retry; all 15 would be 30


@pytest.mark.parametrize("text", [
    "`login` returns 400 for an empty user. Source: gone.py:99",
    "`login` returns 400 for an empty user.\n\nSource: `gone.py:99`\n",
    "- `login` returns 400 for an empty user.\n- **Evidence:** `gone.py:99`\n",
    "Source: gone.py:99",
])
def test_a_broken_source_line_is_reported(repo, text):
    report = V.Verifier(repo, None).check(text)
    assert [c.verdict for c in report.claims if "gone.py" in c.reason] == ["miscited"]


@pytest.mark.parametrize("text, claims", [
    ("Passwords are stored in plain text:\n\n```py\nx\n```\n", 1),
    ("The API never checks tokens, for instance:\n", 1),
    ("The following providers are supported:\n- Gemini\n- OpenAI\n", 1),
    ("The full defaults are:\n\n- `limit` is 2\n- `delay` is 3\n", 2),
    ("The full defaults are:\n- `limit` is 2\n", 1),
    ("Default: `{}`\n", 1),
])
def test_a_lead_in_is_dropped_only_for_what_follows(text, claims):
    assert len(extract_claims(text)) == claims


def test_only_lost_stars_are_repaired():
    assert [c.text for c in extract_claims("**Fast.** It caches every answer it gives.")][-1] == "It caches every answer it gives."
    for text in ("**Retries** are passed through `f(**kw)` here.", "**kwargs are forwarded to the client."):
        assert extract_claims(text)[0].text == text


@pytest.mark.parametrize("path", ["index.ejs", "main.tfvars", "logo.svg", "gone.weird", "go.mod"])
def test_rare_files_are_still_checked(repo, path):
    assert V.is_citation(parse_citations(f"See {path}:9 for it.")[0], repo)


@pytest.mark.parametrize("name", ["np.mod", "Stats.sum", "event.properties", "client.proto"])
def test_a_missing_dotted_name_is_noticed(repo, name):
    assert "does not appear" in V.Pack(extract_claims(f"`{name}` is used in login.")[0], repo).facts[0]


def test_refreshes_do_not_fill_the_disk(upstream):  # noqa: F811
    _, s = upstream
    for _ in range(8):
        I.get_index("o/r", s, refresh=True)
    assert len(checkouts(s)) <= sources.MAX_CHECKOUTS + 1


def test_events_are_valid_sse():
    async def read():
        return [m async for m in api._stream(lambda: iter([{"type": "done", "x": "a\n\nb"}])).body_iterator]

    (message,) = asyncio.run(read())
    assert json.loads(message.removeprefix("data: "))["x"] == "a\n\nb" and message.count("\n\n") == 1


def test_a_slow_batch_does_not_hold_up_the_second_look_of_another(repo):
    class Uneven(LLMClient):
        def _chat(self, messages, tools=None):
            second = messages[0]["content"] == V.SECOND_LOOK
            if not second and "case 7" in messages[1]["content"]:
                time.sleep(0.6)  # the batch with statements 5 to 8
            return LLMResponse("[" + ",".join(json.dumps({
                "id": i, "check": "", "verdict": "contradicted", "quote": "return 400", "at": "auth.py:3",
                "cited_lines_show_it": True, "correction": "400"}) for i in range(1, 9)) + "]")

    text = "\n".join(f"- `login` returns {i} for case {i}." for i in range(1, 9))
    seen = [(e["claim"]["id"], e["claim"]["second_look"]) for e in V.Verifier(repo, Uneven()).stream(text) if e["type"] == "verdict"]
    assert seen.index((1, True)) < seen.index((7, False))
