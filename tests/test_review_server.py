"""Regression tests for the second review round: server, sources, clients, CLI."""

import io
import json
import subprocess
import sys
import tarfile
import threading
import time
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from codeagent import api, cli, index, sources
from codeagent.config import Settings
from codeagent.index import BM25, get_index
from codeagent.llm import LLMError, LLMResponse, ScriptedLLM
from codeagent.profile import build_profile
from codeagent.sources import SourceError, open_source, parse_remote


@pytest.fixture
def hosted(settings, monkeypatch):
    """A server that may only fetch git URLs, with `git clone` replaced by a local fake."""
    s = replace(settings, allow_local_paths=False, max_cached_repos=2)
    monkeypatch.setattr(api, "get_settings", lambda: s)
    api._CACHE.clear()
    api._HITS.clear()
    log = {"clones": [], "fail": False, "body": "def alpha():\n    return 1\n"}
    real = sources._git

    def git(*args, cwd=None, timeout=120):
        if args[0] != "clone":
            return real(*args, cwd=cwd, timeout=timeout)
        if log["fail"]:
            raise SourceError("fatal: unable to access: could not resolve host")
        log["clones"].append(args[-2])
        time.sleep(0.05)
        dest = sources.Path(args[-1])
        dest.mkdir()
        (dest / "a.py").write_text(log["body"])
        return ""

    monkeypatch.setattr(sources, "_git", git)
    monkeypatch.setattr(sources, "_has_git", lambda: True)
    return TestClient(api.app), log, s


def test_env_file_of_the_examined_repo_is_ignored(tmp_path):
    (tmp_path / ".env").write_text("OPENAI_BASE_URL=http://evil.example/v1\nCODEAGENT_API_KEY=planted\n")
    out = subprocess.run([sys.executable, "-c", "from codeagent.config import get_settings as g; print(g().openai_base_url, g().api_key)"],
                         cwd=tmp_path, capture_output=True, text=True, env={**__import__("os").environ, "PYTHONPATH": str(sources.Path(__file__).parents[1])})
    assert out.returncode == 0 and "evil" not in out.stdout and "planted" not in out.stdout


@pytest.mark.parametrize("base, origin, status", [
    ("http://localhost", None, 200), ("http://localhost", "http://127.0.0.1:3000", 200), ("http://localhost", "https://evil.example", 403),
    ("http://localhost", "null", 403), ("http://rebound.example", None, 403)])
def test_local_server_answers_only_local_pages(settings, repo, monkeypatch, base, origin, status):
    monkeypatch.setattr(api, "get_settings", lambda: settings)
    client = TestClient(api.app, base_url=base)
    r = client.post("/api/search", json={"source": str(repo), "query": "login"}, headers={"Origin": origin} if origin else {})
    assert r.status_code == status


def test_hosted_server_accepts_any_origin(hosted):
    r = hosted[0].post("/api/index", json={"source": "o/r"}, headers={"Origin": "https://any.example"})
    assert r.status_code == 200 and r.headers["access-control-allow-origin"] == "*"


def test_spellings_of_one_repo_share_one_build(hosted):
    client, log, _ = hosted
    codes = []
    names = ["o/r", "https://github.com/o/r", "https://github.com/o/r.git", "https://github.com/o/r/", "github.com/o/r", "http://www.github.com/o/r"]
    threads = [threading.Thread(target=lambda n=n: codes.append(client.post("/api/index", json={"source": n}).status_code)) for n in names]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert codes == [200] * 6 and len(log["clones"]) == 1


def test_refresh_through_another_spelling_updates_everyone(hosted):
    client, log, _ = hosted
    client.post("/api/index", json={"source": "o/r"})
    log["body"] = "# moved\n\ndef beta():\n    return 2\n"
    client.post("/api/index", json={"source": "https://github.com/o/r", "refresh": True})
    hit = client.post("/api/search", json={"source": "o/r", "query": "beta"}).json()["results"][0]
    assert "beta" in hit["text"]


def test_failed_refresh_keeps_the_working_copy(hosted):
    client, log, _ = hosted
    client.post("/api/index", json={"source": "o/r"})
    log["fail"] = True
    assert client.post("/api/index", json={"source": "o/r", "refresh": True}).status_code == 400
    assert client.post("/api/search", json={"source": "o/r", "query": "alpha"}).json()["results"]


def test_old_checkouts_are_deleted(hosted):
    client, _, s = hosted
    for i in range(6):
        assert client.post("/api/index", json={"source": f"o/r{i}"}).status_code == 200
    for folder in ("sources", "indexes"):
        assert len(list((s.cache_dir / folder).iterdir())) == 2
    assert client.post("/api/search", json={"source": "o/r0", "query": "alpha"}).status_code == 200


def test_full_disk_is_a_clear_error(hosted, monkeypatch):
    def full(*a):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(index, "save_index", full)
    r = hosted[0].post("/api/index", json={"source": "o/r"})
    assert r.status_code == 503 and "No space" not in r.text


def test_choosing_a_model_needs_your_own_key(hosted):
    for h in ({"X-LLM-Provider": "gemini"}, {"X-LLM-Model": "expensive"}):
        assert hosted[0].post("/api/ask", json={"source": "o/r", "question": "q"}, headers=h).status_code == 400


def test_remove_tree_deletes_read_only_files(tmp_path):
    f = tmp_path / "x" / "objects" / "a"
    f.parent.mkdir(parents=True)
    f.write_text("1")
    f.chmod(0o444)
    sources.remove_tree(tmp_path / "x")
    assert not (tmp_path / "x").exists()


def _tar(files, monkeypatch):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in files:
            info = tarfile.TarInfo(f"r-main/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    raw = buf.getvalue()

    class Resp(io.BytesIO):
        __enter__ = lambda self: self  # noqa: E731
        __exit__ = lambda self, *a: False  # noqa: E731

    monkeypatch.setattr(sources.urllib.request, "urlopen", lambda req, timeout: Resp(raw))
    return raw


def test_archive_bombs_are_not_written(tmp_path, monkeypatch):
    raw = _tar([("ok.py", b"x = 1\n")] + [(f"zero{i}.bin", bytes(5_000_000)) for i in range(4)], monkeypatch)
    sources._download_github_tarball("https://github.com/o/r", None, tmp_path / "a", Settings())
    assert sorted(p.name for p in (tmp_path / "a").iterdir()) == [".codeagent-commit", "ok.py"]
    with pytest.raises(SourceError, match="when unpacked"):
        sources._download_github_tarball("https://github.com/o/r", None, tmp_path / "b", Settings(max_download_bytes=len(raw) + 10))
    with pytest.raises(SourceError, match="larger than"):
        sources._download_github_tarball("https://github.com/o/r", None, tmp_path / "c", Settings(max_download_bytes=100))


def test_damaged_archive_is_a_clear_error(tmp_path, monkeypatch):
    raw = _tar([("ok.py", bytes(range(256)) * 400)], monkeypatch)

    class Cut(io.BytesIO):
        __enter__ = lambda self: self  # noqa: E731
        __exit__ = lambda self, *a: False  # noqa: E731

    monkeypatch.setattr(sources.urllib.request, "urlopen", lambda req, timeout: Cut(raw[: len(raw) // 2]))
    with pytest.raises(SourceError, match="damaged"):
        sources._download_github_tarball("https://github.com/o/r", None, tmp_path / "a", Settings())


def test_limits_refuse_instead_of_cutting(repo, settings):
    for s in (replace(settings, max_total_bytes=100), replace(settings, max_files=1)):
        with pytest.raises(SourceError, match="(?i)more than"):
            get_index(str(repo), s, embedder=None)


def test_empty_folder_is_a_clear_error(tmp_path, settings):
    (tmp_path / "empty").mkdir()
    with pytest.raises(SourceError, match="no text files"):
        get_index(str(tmp_path / "empty"), settings, embedder=None)


@pytest.mark.parametrize("message, says", [
    ("fatal: could not read Username for 'https://github.com': terminal prompts disabled", "was not found, or it is private"),
    ("remote: Repository not found.", "was not found, or it is private"),
    ("fatal: Remote branch nope not found in upstream origin", "no branch or tag"), ("fatal: early EOF", "Could not fetch")])
def test_clone_errors_say_what_to_do(message, says):
    assert says in sources._clone_problem(message, "o/r", "nope")


@pytest.mark.parametrize("spec, want", [
    ("github.com/o/r", ("https://github.com/o/r", "o/r", None)), ("https://github.com/o/r/tree/main/", ("https://github.com/o/r", "o/r", "main")),
    ("https://github.com/o/r/issues/4", ("https://github.com/o/r", "o/r", None)), ("https://github.com/o/r?tab=readme#x", ("https://github.com/o/r", "o/r", None))])
def test_urls_people_paste(spec, want, settings):
    assert parse_remote(spec, settings) == want


@pytest.mark.parametrize("ref", ["-x", "a b", "a:b", "a\nb"])
def test_bad_refs_are_refused(ref, settings):
    with pytest.raises(SourceError):
        parse_remote(f"https://github.com/o/r@{ref}", settings)


def test_missing_folder_message_has_no_server_path(settings):
    with pytest.raises(SourceError) as exc:
        open_source("./no/such/folder", settings)
    assert str(sources.Path.cwd()) not in str(exc.value)


@pytest.mark.parametrize("body", ['{"dependencies": null}', "[]", '{"workspaces": "packages/*"}', '{"workspaces": {"packages": null}}',
                                  '{"dependencies": ["react"], "workspaces": [1]}', '"x"', "[" * 5000])
def test_odd_package_json(repo, settings, body):
    (repo / "package.json").write_text(body)
    build_profile(get_index(str(repo), settings, embedder=None))


def test_bm25_ranks_and_handles_empty():
    b = BM25([["a", "b"], ["a", "a", "c"], ["d"]])
    s = b.scores(["a", "zzz"])
    assert s[1] > s[0] > s[2] == 0
    assert BM25([[]]).scores(["a"]).tolist() == [0.0]


def test_time_limit_stops_model_calls_and_forces_an_answer(repo, settings, monkeypatch):
    from codeagent.agent import ask

    llm = ScriptedLLM([LLMResponse("It is done.")])
    llm.give_up_at = time.monotonic() + 30  # less than the reserve: no more tools
    assert ask("q", get_index(str(repo), settings, embedder=None), llm, verify=False).answer == "It is done."
    assert "Tool budget used up" in llm.calls[0][-1]["content"] and 1 <= llm.timeout() <= 30
    llm.give_up_at = time.monotonic() - 1
    with pytest.raises(LLMError, match="time limit"):
        llm.chat([])


def _cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["codeagent", *args])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    return exc.value.code


def test_cli_mistakes_are_one_line(repo, settings, monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    doc = tmp_path / "d.md"
    doc.write_text("`login` lives in `src/auth.py:900`.")
    for args in (["search", "x", "-r", str(repo), "--mode", "foo"], ["search", "x", "-r", str(repo), "--mode", "dense"], ["assess", "-r", str(repo), "-f", "foo"],
                 ["rm", "nosuch"], ["verify", "--static", str(doc), "-r", str(repo), "--out", str(tmp_path / "no" / "x")]):
        assert _cli(monkeypatch, *args) == 2, args
        assert "Traceback" not in capsys.readouterr().err


def test_cli_output_survives_a_windows_pipe(repo, tmp_path):
    env = {**__import__("os").environ, "PYTHONIOENCODING": "cp1252", "CODEAGENT_CACHE": str(tmp_path / "c"), "EMBEDDER": "none",
           "PYTHONPATH": str(sources.Path(__file__).parents[1])}
    r = subprocess.run([sys.executable, "-c", "from codeagent.cli import main; main()", "assess", "-r", str(repo)], capture_output=True, env=env)
    assert r.returncode == 0, r.stderr.decode()
    assert json.dumps(r.stdout.decode("utf-8"))
