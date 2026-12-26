"""Defects found by the live benchmark and the seventh review round."""

import json

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from codeagent import api, cli
from codeagent import verify as V
from codeagent.assess import assess
from codeagent.claims import extract_claims, parse_citations
from codeagent.config import get_settings
from codeagent.index import build_index
from codeagent.llm import LLMResponse
from codeagent.llm.base import LLMClient, LLMError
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


BROKEN = """`login` returns 400 without a user.

**Sources:**
- `src/gone.py:4`
- `auth.py:900`

### Retries (`src/lost.py:10-20`)

Jobs are retried 3 times, see `auth.py` line 901. It is also in `auth.py` (lines 902-903).
"""


def test_every_broken_reference_is_found_without_a_model(repo):
    bad = [c.reason for c in V.Verifier(repo, None).check(BROKEN).claims if c.verdict == "miscited"]
    assert len(bad) == 5 and all(any(x in b for b in bad) for x in (":4-4", ":900", ":10-20", ":901", ":902-903"))
    good = "**Sources:**\n- `auth.py:3`\n\n### Login (`auth.py:1-3`)\n\n`login` returns 400, see auth.py, line 3.\n"
    assert [c.verdict for c in V.Verifier(repo, None).check(good).claims] == ["unchecked"]


@pytest.mark.parametrize("text, found", [
    ("See `src/a.py` line 12.", ["src/a.py:12"]), ("In a.py, lines 3-9 it stops.", ["a.py:3-9"]),
    ("Look at a.py (L12).", ["a.py:12"]), ("a.py has 12 lines and line 3 is long.", []), ("Read a.py line by line.", []),
    ("The pipeline 5 runs a.py.", [])])
def test_line_numbers_in_words(text, found):
    assert [str(c) for c in parse_citations(text)] == found


def test_a_missing_file_is_reported_but_settles_little(repo):
    said = "Login is handled in `src/gone.py` for all users."
    assert "src/gone.py" in V.Verifier(repo, None).check(said).claims[0].reason
    for verdict in ("supported", "contradicted"):
        llm = Says(json.dumps([{**ROW, "verdict": verdict, "check": "x", "quote": "F1"}]))
        assert V.Verifier(repo, llm).check(said).claims[0].verdict == "unproven"
    for fine in ("Settings live in `~/.config/tool/x.json`.", "Pass `path/to/file.py` to it.", "It reads `/etc/x/y.conf` first."):
        assert not V.mentioned_files(extract_claims(fine)[0])


@pytest.mark.parametrize("text, denies", [
    ("Removes the unused `md5_password` helper", True), ("- Removes `md5_password`", True), ("Drop `md5_password`", True),
    ("This PR removes the legacy `md5_password` helper", True), ("Deletes `md5_password`.", True),
    ("Removes `trailing_slash` from the path.", None), ("Drops `old_rows` after an hour.", None),
    ("The server exits with an error if `SECRET_TOKEN` is not defined.", None),
    ("Login returns 400 when `user_name` is missing.", None), ("If there is no `session_token`, login returns 401.", None),
    ("It falls back to 30 seconds when `timeout_ms` is not present.", None),
    ("Requests that do not use `auth_header` are rejected.", None)])
def test_conditions_are_no_denials_and_removals_are(text, denies):
    assert V._denies(text, text.split("`")[1]) is denies


@pytest.mark.parametrize("text, n", [
    ("Das Passwort ist lang. Über den Port 8080 läuft der Server.", 2), ("El puerto es 8080. Él valida al usuario.", 2),
    ("Пароль короче 8 символов даёт 422. Порт 8080 открыт.", 2), ("パスワードは SHA-256 です。ポートは 8080 です。", 2),
    ("It checks users, passwords, etc. The port is 8080.", 2), ("It uses e.g. Redis on port 8080.", 1),
    ("• `login` returns 400\n• The port is 8080\n• The TTL is 3600", 3), ("> - `login` returns 400\n> - The port is 8080", 2),
    ("The file is read by node.js v20. it then stops at 8080.", 1)])
def test_sentences_and_lists_are_split(text, n):
    assert len(extract_claims(text)) == n


def test_paths_with_the_repo_or_diff_prefix(repo):
    name = repo.source.name.rsplit("/", 1)[-1]
    assert [V.resolve_path(p, repo) for p in (f"{name}/auth.py", "b/auth.py", "other/auth.py")] == ["auth.py", "auth.py", None]


def test_assess_reads_tool_settings_in_pyproject(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    (tmp_path / "pyproject.toml").write_text("[tool.ruff]\nline-length = 100\n\n[tool.mypy]\nstrict = true\n")
    idx = build_index(open_source(str(tmp_path), get_settings()), get_settings(), embedder=HashEmbedder())
    assert assess(idx)["hygiene"]["lint_config"] and assess(idx)["hygiene"]["type_checking"]


def test_missing_extras_say_how_to_install_them(monkeypatch):
    def fail(*a):
        raise ImportError("No module named 'x'")

    monkeypatch.setattr("codeagent.mcp_server.build_server", fail)
    r = CliRunner().invoke(cli.app, ["mcp"])
    assert r.exit_code == 2 and "codeagent[mcp]" in r.output and "Traceback" not in r.output


def test_a_rate_limit_is_waited_out_while_there_is_time(monkeypatch):
    now = [0.0]
    monkeypatch.setattr("codeagent.llm.base.time.monotonic", lambda: now[0])
    monkeypatch.setattr("codeagent.llm.base.time.sleep", lambda s: now.__setitem__(0, now[0] + s))

    class Limited(LLMClient):
        def _chat(self, messages, tools=None):
            if now[0] < 150:
                exc = RuntimeError("Too many requests")
                exc.status_code = 429
                raise exc
            return LLMResponse("ok")

    llm = Limited()
    llm.give_up_at = 240
    assert llm.chat([]).content == "ok" and now[0] < 185
    now[0], llm.give_up_at = 0.0, 100
    with pytest.raises(LLMError):
        llm.chat([])
    assert now[0] <= 100
