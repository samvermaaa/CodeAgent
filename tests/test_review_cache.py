"""Defects from the third review round: server, cache, CLI and report output."""

import asyncio
import json
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from codeagent import api, sources
from codeagent import index as I
from codeagent.assess import scan, to_sarif
from codeagent.config import get_settings
from codeagent.sources import SourceError, describe, is_remote, list_files, open_source, parse_remote
from tests.conftest import HashEmbedder


@pytest.fixture
def upstream(monkeypatch, tmp_path):
    """A fake GitHub: `files` is what the next clone of any repo contains."""
    files = {"a.py": "def f():\n    return 1\n"}

    def git(*args, cwd=None, timeout=0):
        if args[0] == "clone":
            root = sources.Path(args[-1])
            root.mkdir(parents=True)
            for name, text in files.items():
                (root / name).write_text(text)
            return ""
        raise SourceError("no git here")

    monkeypatch.setattr(sources, "_has_git", lambda: True)
    monkeypatch.setattr(sources, "_git", git)
    return files, replace(get_settings(), cache_dir=tmp_path / "cache", embedder="none")


def checkouts(s):
    return list((s.cache_dir / "sources").glob("*"))


def test_an_index_of_a_local_folder_is_closed_when_local_paths_are_off(tmp_path):
    (tmp_path / "diary.py").write_text("secret = 'dear diary'\n")
    s = replace(get_settings(), cache_dir=tmp_path / "c", embedder="none")
    I.get_index(str(tmp_path), s)
    closed = replace(s, allow_local_paths=False)
    for fn in (lambda: I.get_index(str(tmp_path), closed), lambda: describe(str(tmp_path), closed)):
        with pytest.raises(SourceError, match="disabled"):
            fn()
    assert I.list_indexes(s) and I.list_indexes(closed) == []


def test_a_refused_repo_leaves_nothing_on_disk(upstream):
    files, s = upstream
    files["big.py"] = "x = 1\n" * 400
    with pytest.raises(SourceError):
        I.get_index("o/r", replace(s, max_total_bytes=1000))
    assert checkouts(s) == []


def test_refresh_fetches_again_even_without_an_index(upstream, monkeypatch):
    files, s = upstream
    monkeypatch.setattr(I, "CHECKOUT_GRACE_S", 0)
    I.delete_index(s, I.get_index("o/r", s).source.repo_id)
    files["a.py"] = "def f():\n    return 2\n"
    assert "return 2" in I.get_index("o/r", s, refresh=True).read("a.py")
    assert len(checkouts(s)) == 1


def test_a_failed_refresh_keeps_the_old_copy_whole(upstream):
    files, s = upstream
    old = I.get_index("o/r", s)
    files["a.py"] = "x = 2\n" * 900
    with pytest.raises(SourceError):
        I.get_index("o/r", replace(s, max_total_bytes=1000), refresh=True)
    again = I.get_index("o/r", s)
    assert again.source.root == old.source.root and "return 1" in again.read("a.py") and len(checkouts(s)) == 1


def test_a_summary_counts_against_the_rate_limit(tmp_path, monkeypatch):
    (tmp_path / "a.py").write_text("x = 1\ny = 2\n")
    monkeypatch.setattr(api, "RATE_LIMIT", 1)
    monkeypatch.setattr(api, "_llm", lambda s: None)
    api._HITS.clear()
    client = TestClient(api.app, base_url="http://localhost")
    body = {"source": str(tmp_path), "summary": True}
    assert [client.post("/api/assess", json=body).status_code for _ in range(2)] == [200, 429]
    assert client.post("/api/assess", json={**body, "summary": False}).status_code == 200
    api._HITS.clear()


def test_passwords_never_reach_the_report(tmp_path):
    (tmp_path / "a.py").write_text("password = 'S3cr3t!pa$$w0rd'\npwd = 'hunter2pass'; eval(input())\n")
    findings, _ = scan(I.build_index(open_source(str(tmp_path), get_settings()), get_settings(), HashEmbedder()))
    assert len(findings) == 3 and not any(x in json.dumps(findings) for x in ("t!pa", "hunter2", "w0rd"))


def test_a_file_with_one_short_statement_is_scanned_and_searchable(tmp_path):
    (tmp_path / "a.py").write_text("x = eval(input())\n")
    idx = I.build_index(open_source(str(tmp_path), get_settings()), get_settings(), HashEmbedder())
    assert scan(idx)[0] and idx.search("eval input", k=1)


def test_odd_file_names_are_quoted_in_links_and_sarif():
    src = sources.Source("s", "o/r", sources.Path("."), "abc", "https://github.com/o/r")
    assert src.blob_url("C#/a b.cs", 1).endswith("/blob/abc/C%23/a%20b.cs#L1")
    assert "a%23b.py" in json.dumps(to_sarif({"findings": [
        {"rule": "py.eval", "title": "t", "severity": "low", "path": "a#b.py", "line": 1, "snippet": "", "help": "", "in_tests": False}]}))


def test_specs():
    s = get_settings()
    assert parse_remote("https://github.com/o/r@feature/x", s) == ("https://github.com/o/r", "o/r", "feature/x")
    assert not is_remote("./missing") and not is_remote("../missing")


def test_file_names_that_are_not_utf8_are_left_out(tmp_path, monkeypatch):
    (tmp_path / "a.py").write_text("x = 1")
    monkeypatch.setattr(sources, "_walk_with_gitignore", lambda root: ["a.py", "caf\udce9.py"])
    assert list_files(open_source(str(tmp_path), get_settings()), get_settings()) == ["a.py"]


def test_configuration_mistakes_are_one_line(tmp_path, monkeypatch):
    (tmp_path / "a.py").write_text("x = 1\ny = 2\n")
    with pytest.raises(SourceError, match="embedder"):
        I.get_index(str(tmp_path), replace(get_settings(), embedder="foo"))
    from codeagent.config import _int
    monkeypatch.setenv("MAX_FILES", "")
    assert _int("MAX_FILES", 7) == 7


def test_mcp_clients_see_why_a_tool_failed():
    pytest.importorskip("mcp")
    from mcp.server.mcpserver.exceptions import ToolError

    from codeagent.mcp_server import build_server
    with pytest.raises(ToolError, match="Pass `repo`"):
        asyncio.run(build_server().call_tool("search_code", {"query": "x"}))


def test_claude_gets_its_thinking_and_the_tool_definitions_back():
    pytest.importorskip("anthropic")
    from types import SimpleNamespace as NS

    from codeagent.llm.anthropic_client import AnthropicClient
    sent = {}
    client = AnthropicClient("k", "m")
    client._client = NS(messages=NS(create=lambda **kw: sent.update(kw) or NS(content=[], usage=NS(input_tokens=1, output_tokens=1))))
    raw = [NS(type="thinking"), NS(type="tool_use")]
    client._chat([{"role": "user", "content": "q"},
                  {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "name": "grep", "arguments": {}}], "raw": raw},
                  {"role": "tool", "tool_call_id": "1", "content": "x"}], None)
    assert sent["messages"][1]["content"] is raw and sent["tools"] and sent["tool_choice"] == {"type": "none"}
