"""Defects from the sixth review round."""

import json
import time

import pytest

from codeagent import api
from codeagent import verify as V
from codeagent.claims import extract_claims, parse_citations
from codeagent.config import get_settings
from codeagent.index import build_index
from codeagent.sources import open_source
from tests.conftest import HashEmbedder
from tests.test_verify import check, reply, verdict


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    root = tmp_path_factory.mktemp("r6")
    (root / "auth.py").write_text("def login(user):\n    if not user:\n        return 400\n\n\n\ndef logout():\n    return 204\n")
    return build_index(open_source(str(root), get_settings()), get_settings(), embedder=HashEmbedder())


@pytest.mark.parametrize("source, broken", [("auth.py:7-8", 0), ("gone.py:7-9", 1)])
@pytest.mark.parametrize("layout", [
    "## Login\n\n`login` returns 400 without a user (`auth.py:1-3`).\n\n## Logout\n\n**File:** `{}`\n\n`logout` returns 204.\n",
    "1. **Login**\n   - File: auth.py:1-3\n   - `login` returns 400 without a user.\n2. **Logout**\n   - File: {}\n   - `logout` returns 204.\n",
])
def test_a_file_line_never_spoils_another_statement(repo, layout, source, broken):
    llm = [reply(*[verdict(i, quote="return 400", at="auth.py:3") for i in (1, 2)],
                 *[verdict(i, quote="return 204", at="auth.py:8") for i in (3, 4)])] * 3
    got = {c.text: c.verdict for c in check(repo, layout.format(source), *llm).claims}
    wrong = [t for t, v in got.items() if v != "supported"]
    assert len(wrong) == broken and all("File" in t for t in wrong) and len(got) == 2 + broken


def test_a_repaired_source_line_is_checked_again(repo):
    v = V.Verifier(repo, None)
    assert v.check("`login` returns 400 without a user. Source: `gone.py:9`").claims[0].verdict == "miscited"
    assert v.check("`login` returns 400 without a user. Source: `auth.py:1-3`").claims[0].verdict == "unchecked"


@pytest.mark.parametrize("text, denies", [
    ("`prune_users` removes deleted accounts every night.", False),
    ("`list_exports` lists unused exports.", False),
    ("`check_env` reports missing variables at startup.", False),
    ("`gc_sweep` collects dead sessions.", False),
    ("`find_files` returns missing files as an empty list.", False),
    ("The worker drops `stale_jobs` after an hour.", False),
    ("It deletes `tmp_dir` after the upload.", False),
    ("The function removes `trailing_slash` from the path.", None),
    ("`get_user` does not call the database.", None),
    ("`get_user` never calls the database.", False),
    ("`get_user` does not import yaml.", None),
    ("`Token_Store` class does not contain a lock.", None),
    ("If no `timeout_ms` is given, the limit is 30 seconds.", None),
    ("`retry_policy` is not used when the method is POST.", None),
    ("`retry_policy` settings do not exist.", True),
    ("`foo_bar` methods no longer exist.", True),
    ("There is no configurable `retry_policy`.", True),
    ("The repo has no public `retry_policy`.", True),
    ("There is no built-in `retry_policy` option.", True),
    ("The code does not define its own `retry_policy`.", True),
    ("`retry_policy` could not be found.", True),
    ("`retry_policy` isn\u2019t used anywhere.", True),
    ("Neither `retry_policy` nor baz exists.", None),
    ("Without `retry_policy` it fails.", None),
])
def test_only_plain_wording_denies_a_name(text, denies):
    assert V._denies(text, text.split("`")[1]) is denies


def test_denials_are_found_quickly():
    for filler in ("none ", "nothing of ", "no x ", "does not use a "):
        t0 = time.perf_counter()
        V._denies(filler * 2500 + "`abc_def` is used.", "abc_def")
        assert time.perf_counter() - t0 < 0.3


def test_odd_characters_do_not_break_a_stream():
    line = api._sse({"type": "verdict", "check": "ok \ud83d", "text": "a\u2028b"})
    assert line.encode("utf-8") and len(line.splitlines()) == 2 and json.loads(line[5:])["text"] == "a\u2028b"


@pytest.mark.parametrize("host", ["auth.service:8080", "api.service:3000"])
def test_service_names_are_not_files(repo, host):
    assert not [c for c in parse_citations(f"The gateway proxies to `{host}` by default.") if V.is_citation(c, repo)]


def test_a_label_line_is_marked_as_one():
    assert [(c.text, c.source) for c in extract_claims("File: `auth.py:1-3`\n\n`login` returns 400.\n")] == \
        [("File: `auth.py:1-3`", True), ("`login` returns 400.", False)]
