import io
import json
import tarfile

import pytest

from codeagent import assess as A
from codeagent import sources
from codeagent.config import Settings
from codeagent.llm.anthropic_client import to_anthropic
from codeagent.llm.openai_client import to_openai_messages
from codeagent.sources import SourceError, parse_remote


@pytest.mark.parametrize("spec,expected", [
    ("pallets/flask", ("https://github.com/pallets/flask", "pallets/flask", None)),
    ("pallets/flask@3.0.0", ("https://github.com/pallets/flask", "pallets/flask", "3.0.0")),
    ("https://github.com/a/b.git", ("https://github.com/a/b", "a/b", None)),
    ("https://github.com/a/b/tree/dev", ("https://github.com/a/b", "a/b", "dev")),
    ("https://gitlab.com/group/sub/proj", ("https://gitlab.com/group/sub/proj", "group/sub/proj", None)),
])
def test_parse_remote(settings, spec, expected):
    assert parse_remote(spec, settings) == expected


@pytest.mark.parametrize("spec", ["http://evil.example/a/b", "https://evil.example/a/b", "https://user:pw@github.com/a/b",
                                  "https://github.com:8443/a/b", "https://github.com/onlyowner", "file:///etc"])
def test_parse_remote_rejects(settings, spec):
    with pytest.raises(SourceError):
        parse_remote(spec, settings)


def test_local_paths_can_be_disabled(repo, settings):
    from dataclasses import replace

    with pytest.raises(SourceError):
        sources.open_source(str(repo), replace(settings, allow_local_paths=False))


def test_tarball_fallback_extracts_safely(tmp_path, monkeypatch):
    buf = io.BytesIO()
    sha = "3541888878c4d303a8bc2ad61815f4e048f55a5d"
    # like GitHub's archives: the commit id in the pax global header, the folder named after the ref
    with tarfile.open(fileobj=buf, mode="w:gz", format=tarfile.PAX_FORMAT, pax_headers={"comment": sha}) as tar:
        for name, data in [("b-abc1234/src/ok.py", b"x = 1\n"), ("b-abc1234/../../evil.py", b"pwn\n"),
                           ("b-abc1234/.env", b"SECRET=1\n")]:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    payload = buf.getvalue()

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(sources.urllib.request, "urlopen", lambda req, timeout: Resp(payload))
    dest = tmp_path / "out"
    sources._download_github_tarball("https://github.com/a/b", None, dest, Settings())
    assert (dest / "src" / "ok.py").read_text() == "x = 1\n"
    assert not (tmp_path / "evil.py").exists() and not (dest / ".env").exists()
    assert (dest / ".codeagent-commit").read_text() == sha


def test_message_conversion_for_providers():
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "name": "grep", "arguments": {"pattern": "x"}},
                                                                  {"id": "2", "name": "grep", "arguments": {"pattern": "y"}}]},
            {"role": "tool", "tool_call_id": "1", "name": "grep", "content": "{}"},
            {"role": "tool", "tool_call_id": "2", "name": "grep", "content": "{}"}]
    oa = to_openai_messages(msgs)
    assert json.loads(oa[2]["tool_calls"][0]["function"]["arguments"]) == {"pattern": "x"}
    assert oa[3] == {"role": "tool", "tool_call_id": "1", "content": "{}"}
    system, an = to_anthropic(msgs)
    assert system == "sys"
    assert [b["type"] for b in an[1]["content"]] == ["tool_use", "tool_use"]
    assert len(an) == 3 and [b["tool_use_id"] for b in an[2]["content"]] == ["1", "2"]  # results merged


def test_assess_finds_seeded_issues_and_renders(index):
    report = A.assess(index)
    rules = {(f["rule"], f["path"]) for f in report["findings"]}
    assert ("secret.aws-key", "config/settings.py") in rules
    assert ("secret.assignment", "config/settings.py") in rules
    assert ("py.sql-format", "config/settings.py") in rules
    aws = next(f for f in report["findings"] if f["rule"] == "secret.aws-key")
    assert "QQQQQQQQQQQQ" not in aws["snippet"]  # secrets are redacted in the report
    assert report["hygiene"]["readme"] is False
    md = A.to_markdown(report)
    assert "## Findings" in md and "config/settings.py:1" in md
    sarif = A.to_sarif(report)
    assert sarif["version"] == "2.1.0" and sarif["runs"][0]["results"]


@pytest.mark.parametrize("status,text", [(401, "Incorrect API key provided: sk-ab***yz"), (400, "API key not valid. Please pass a valid API key.")])
def test_a_refused_key_stops_the_check(index, status, text):
    from codeagent.llm import KeyRefused, LLMClient
    from codeagent.verify import Verifier

    class Refused(LLMClient):
        provider, tries = "openai", 0

        def _chat(self, messages, tools=None):
            self.tries += 1
            exc = RuntimeError(text)
            exc.status_code = status
            raise exc

    llm = Refused()
    with pytest.raises(KeyRefused, match="openai refused the API key") as got:
        Verifier(index, llm).check("`login` returns None.")
    assert llm.tries == 1 and "sk-ab" not in str(got.value)
