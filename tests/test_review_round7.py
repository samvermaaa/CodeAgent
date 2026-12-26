"""Defects found by the live benchmark and the seventh review round."""

import json

import pytest
from fastapi.testclient import TestClient

from codeagent import api
from codeagent import verify as V
from codeagent.config import get_settings
from codeagent.index import build_index
from codeagent.llm import LLMResponse
from codeagent.llm.base import LLMClient
from codeagent.sources import open_source
from tests.conftest import HashEmbedder

ROW = {"id": 1, "verdict": "supported", "check": "ok \ud83d", "quote": "return 400", "at": "auth.py:3"}


class Says(LLMClient):
    provider = model = "fake"

    def __init__(self, text):
        self.text = text

    def _chat(self, messages, tools=None):
        return LLMResponse(self.text)


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    root = tmp_path_factory.mktemp("r7")
    (root / "auth.py").write_text("def login(user):\n    if not user:\n        return 400\n")
    return build_index(open_source(str(root), get_settings()), get_settings(), embedder=HashEmbedder())


@pytest.mark.parametrize("reply", [json.dumps([ROW]), json.dumps([ROW], ensure_ascii=False)])
def test_half_an_emoji_from_the_model_is_not_a_server_error(repo, monkeypatch, reply):
    monkeypatch.setattr(api, "create_llm", lambda s: Says(reply))
    monkeypatch.setattr(api, "_index", lambda *a, **k: repo)
    client = TestClient(api.app, base_url="http://127.0.0.1", client=("127.0.0.1", 5), raise_server_exceptions=False)
    r = client.post("/api/verify", json={"source": "x/y", "text": "`login` returns 400 without a user."})
    assert r.status_code == 200 and r.json()["claims"][0]["verdict"] == "supported"


def test_a_batch_that_breaks_costs_only_itself(repo, monkeypatch):
    real = V.Verifier._judge

    def judge(self, batch, packs, results):
        if batch[0].id == 1:
            raise ZeroDivisionError
        return real(self, batch, packs, results)

    monkeypatch.setattr(V.Verifier, "_judge", judge)
    llm = Says(json.dumps([{**ROW, "id": i, "check": "ok"} for i in range(1, 9)]))
    got = V.Verifier(repo, llm).check("\n".join(f"- `login` returns 400 in case {i}." for i in range(8))).claims
    assert [c.verdict for c in got] == ["unchecked"] * 4 + ["supported"] * 4


def test_a_second_look_that_breaks_softens_the_first_verdict(repo, monkeypatch):
    monkeypatch.setattr(V.Verifier, "_investigate", lambda *a: 1 / 0)
    llm = Says(json.dumps([{**ROW, "verdict": "contradicted", "check": "no"}]))
    assert V.Verifier(repo, llm).check("`login` returns 500 without a user.").claims[0].verdict == "unproven"
