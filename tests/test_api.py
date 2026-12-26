import json
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from codeagent import api
from codeagent.llm import LLMResponse, ScriptedLLM, ToolCall, create_llm


@pytest.fixture
def client(settings, monkeypatch):
    monkeypatch.setattr(api, "get_settings", lambda: settings)
    api._CACHE.clear()
    api._HITS.clear()
    return TestClient(api.app, base_url="http://localhost")


def _script():
    return ScriptedLLM([LLMResponse(None, [ToolCall("1", "find_symbol", {"name": "login"})]),
                        LLMResponse("Login is handled by `src/auth.py:31-35`.")])


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok" and body["llm"]["provider"] == "gemini"


def test_index_and_search(client, repo):
    summary = client.post("/api/index", json={"source": str(repo)}).json()
    assert summary["files"] >= 7 and summary["modes"] == ["bm25"]
    res = client.post("/api/search", json={"source": str(repo), "query": "rate limiter allow"}).json()
    assert res["results"][0]["path"] == "api/routes.js"


def test_ask_json_and_stream(client, repo, monkeypatch):
    monkeypatch.setattr(api, "create_llm", lambda s: _script())
    body = client.post("/api/ask", json={"source": str(repo), "question": "Where is login?"}).json()
    assert body["citations"][0]["grounded"] is True

    with client.stream("POST", "/api/ask/stream", json={"source": str(repo), "question": "Where is login?"}) as r:
        events = [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: ")]
    types = [e["type"] for e in events]
    assert types[0] == "status" and types[1] == "repo"
    assert "tool_call" in types and "answer" in types and types[-1] == "done"


def test_validation_auth_and_byok_rules(client, repo, settings, monkeypatch):
    assert client.post("/api/ask", json={"source": str(repo), "question": ""}).status_code == 422
    r = client.post("/api/ask", json={"source": str(repo), "question": "q"}, headers={"X-LLM-Key": "k"})
    assert r.status_code == 400
    r = client.post("/api/ask", json={"source": str(repo), "question": "q"}, headers={"X-LLM-Provider": "cohere"})
    assert r.status_code == 400

    monkeypatch.setattr(api, "get_settings", lambda: replace(settings, api_key="s3cret"))
    assert client.post("/api/index", json={"source": str(repo)}).status_code == 401
    ok = client.post("/api/index", json={"source": str(repo)}, headers={"Authorization": "Bearer s3cret"})
    assert ok.status_code == 200


def test_file_endpoint_obeys_tool_rules(client, repo):
    ok = client.get("/api/file", params={"source": str(repo), "path": "src/auth.py", "start": 10, "end": 12})
    assert ok.status_code == 200 and "hash_password" in ok.json()["content"]
    assert client.get("/api/file", params={"source": str(repo), "path": ".env", "start": 1}).status_code == 404


def test_rate_limit(client, repo, monkeypatch):
    monkeypatch.setattr(api, "RATE_LIMIT", 2)
    monkeypatch.setattr(api, "create_llm", lambda s: ScriptedLLM([LLMResponse("ok")] * 5))
    codes = [client.post("/api/ask", json={"source": str(repo), "question": "q"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_caller_openai_key_never_goes_to_the_servers_endpoint(settings, monkeypatch):
    nvidia = "https://integrate.api.nvidia.com/v1"
    monkeypatch.setenv("OPENAI_BASE_URL", nvidia)  # the SDK falls back to this when base_url is None
    server = replace(settings, llm_provider="openai", openai_api_key="server-key", openai_base_url=nvidia)

    def target(s):
        client = create_llm(s)._client
        return client.base_url.host, client.api_key

    assert target(server.with_llm("openai", "caller-key")) == ("api.openai.com", "caller-key")
    assert target(server.with_llm("openai", None)) == ("integrate.api.nvidia.com", "server-key")


def test_a_quiet_stream_is_kept_alive(client, repo, monkeypatch):
    """A model call can take a minute. Without a sign of life, whatever sits in between drops the connection."""
    import time

    from codeagent import agent, api

    def slow(*_a, **_k):
        time.sleep(0.5)
        yield {"type": "done", "answer": "ok"}

    monkeypatch.setattr(api, "PING_S", 0.1)
    monkeypatch.setattr(api, "_llm", lambda s: ScriptedLLM([]))
    monkeypatch.setattr(agent, "stream_agent", slow)
    r = client.post("/api/ask/stream", json={"source": str(repo), "question": "Where is login?"})
    assert ": still working" in r.text and '"type": "done"' in r.text
    assert r.text.index(": still working") < r.text.index('"type": "done"')
