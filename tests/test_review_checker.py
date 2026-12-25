"""Defects from the third review round: true statements that could not be proven, and false facts given to the judge."""

import json
import time

import pytest

from codeagent import verify as V
from codeagent.agent import _bare
from codeagent.claims import extract_claims, parse_citations
from codeagent.config import get_settings
from codeagent.index import build_index
from codeagent.sources import open_source
from codeagent.tools import Toolbox
from tests.conftest import HashEmbedder
from tests.test_verify import check, reply, verdict

FILES = {
    "a.py": "def is_admin(u):\n    return False\n\n\ndef boot(retries=3, *args):\n    while True:\n        pass\n",
    "a.js": "function ok() {\n  return true;\n}\n",
    "a.go": "package a\n\nfunc F() error {\n\treturn nil\n}\n",
    "A.java": "class A {\n  int n() {\n    return 42;\n  }\n}\n",
    "package.json": '{\n  "private": true\n}\n',
    "pyproject.toml": "[project]\nname = 'x'\n",
    "docker-compose.yml": "services: {}\n",
    "web/index.ts": "export const a = 1\n",
    "api/index.ts": "export const b = 1\n",
    "requirements.txt": "# pins\nfastapi==0.110.0\n",
    "conn.c": "/* limits\n   at most 128 users */\n#define MAX_CONN 128\n",
    "s.css": "#header { color: red; }\n",
    "c.yaml": "retries: 3  # it never retries more than five times\n",
    "h.py": 'import hashlib\n\n\ndef digest(p):\n    """Return a SHA-512 digest of p."""\n    return hashlib.sha256(p).digest()\n\n\nx = digest(b"")\n',
    "d.py": '"""Example:\n\n    client.connect(timeout=30)\n"""\nimport client\n\nclient.connect(timeout=30)\n',
    "far.py": "base_limit = 2 + 0\n" + "# filler\n" * 90 + "suggest(base_limit)\n",
    "u.py": "Überweisung = 1\n",
    "big.js": "var a=1;" * 900 + "var onlyHere=2;\n",
}


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    root = tmp_path_factory.mktemp("r3")
    for name, text in FILES.items():
        (root / name).parent.mkdir(exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    return build_index(open_source(str(root), get_settings()), get_settings(), embedder=HashEmbedder())


def judge(repo, text, v="supported", quote="", at="", **kw):
    return check(repo, text, reply(verdict(v=v, quote=quote, at=at, **kw))).claims[0]


@pytest.mark.parametrize("text, quote, at", [
    ("`is_admin` always returns False (`a.py:1-2`).", "return False", "a.py:2"),
    ("`boot` retries 3 times by default (`a.py:5`).", "retries=3", "a.py:5"),
    ("`boot` loops forever until stopped (`a.py:5-7`).", "while True:", "a.py:6"),
    ("`ok` always returns true (`a.js:1-3`).", "return true;", "a.js:2"),
    ("`F` never returns an error (`a.go:3-5`).", "return nil", "a.go:4"),
    ("`n` returns 42 every time (`A.java:2-4`).", "return 42;", "A.java:3"),
    ("The package is private (`package.json:2`).", '"private": true', "package.json:2"),
    ("It pins FastAPI 0.110.0 (`requirements.txt:2`).", "fastapi==0.110.0", "requirements.txt:2"),
    ("At most 128 connections are open (`conn.c:3`).", "#define MAX_CONN 128", "conn.c:3"),
    ("The header text is red (`s.css:1`).", "#header { color: red; }", "s.css:1"),
    ("The client connects with a 30 second timeout.", "client.connect(timeout=30)", "d.py:3"),
    ("The client connects with a 30 second timeout.", "client.connect(timeout=30)", ""),
    ("`is_admin` is false, `boot` retries 3 times.", "def is_admin(u):\ndef boot(retries=3, *args):", "a.py"),
])
def test_true_statements_can_be_proven(repo, text, quote, at):
    got = judge(repo, text, "Supported", quote, at or "")
    assert got.verdict == "supported", got.reason


@pytest.mark.parametrize("text, quote, at", [
    ("`digest` returns a SHA-512 digest.", 'def digest(p):\n    """Return a SHA-512 digest of p."""', "h.py:4"),
    ("At most 128 users are allowed.", "at most 128 users", "conn.c:2"),
    ("It never retries more than five times.", "it never retries more than five times", "c.yaml:1"),
    ("`is_admin` always returns False.", "return False", ""),  # which one? the judge must say where
    ("`is_admin` always returns False.", "pass", "a.py:7"),
])
def test_comments_and_vague_quotes_prove_nothing(repo, text, quote, at):
    assert judge(repo, text, "supported", quote, at).verdict == "unproven"


@pytest.mark.parametrize("text", [
    "Settings live in `pyproject.toml`.", "Start it with `docker-compose.yml`.", "The `web` folder holds the UI.",
    "Tests are in `Login.test.tsx` here.", "Amounts come from `Überweisung` directly.", "It reads `onlyHere` at the start."])
def test_files_folders_and_odd_names_are_not_reported_missing(repo, text):
    assert not any("does not appear" in f for f in V.Pack(extract_claims(text)[0], repo).facts)


def test_a_missing_name_supports_a_negative_statement_only(repo):
    assert judge(repo, "Nothing in this repo uses `redis` at all.", "supported", "[F1]").verdict == "supported"
    assert judge(repo, "There is no `rate_limit` function in the code.", "contradicted", "F1").verdict == "unproven"
    assert judge(repo, "Sessions are stored in `redis` here.", "contradicted", "F1: not there").verdict == "contradicted"


def test_a_list_of_callers_does_not_prove_a_number_and_a_wrong_citation_shows(repo):
    assert judge(repo, "`digest` uses SHA-512 for this.", "supported", "F1").verdict == "unproven"
    assert judge(repo, "`digest` is called once (`a.py:1`).", "supported", "F1", cited_lines_show_it=False).verdict == "miscited"
    assert judge(repo, "`digest` is called once (`h.py:9`).", "supported", "F1", cited_lines_show_it=False).verdict == "supported"


@pytest.mark.parametrize("text, want", [
    ("src/auth.py:35: returns 400", ["src/auth.py:35"]),
    ("src/auth.py:10-20: returns 400", ["src/auth.py:10-20"]),
    ("see `src/auth.py`:10-20 for it", ["src/auth.py:10-20"]),
    ("see [`src/auth.py`](src/auth.py):10 for it", ["src/auth.py:10"]),
    ("api.example.co.uk:443", []),
])
def test_citations_in_review_style(text, want):
    assert [str(c) for c in parse_citations(text)] == want


def test_docker_images_are_not_files_and_ambiguous_paths_say_so(repo):
    def static(text):
        return V.verify_text(text, repo, None).claims[0]
    for text in ("Uses the `bitnami/redis:7` image in production.", "Needs node.js:18 or newer to run."):
        assert static(text).verdict == "unchecked"
    assert "ambiguous: 2 files" in static("It exports a constant (`index.ts:1`).").reason
    assert static("It exports a constant (`web/nope.ts:1`).").verdict == "miscited"


def test_a_file_that_exists_but_is_not_indexed_is_not_called_missing(repo):
    (repo.source.root / "package-lock.json").write_text("{}")
    assert V.verify_text("Versions are locked (`package-lock.json:1`).", repo, None).claims[0].verdict == "unchecked"


@pytest.mark.parametrize("pattern", ["(a?){26}a{26}!", "(?:a|a){8}(?:a|a){8}(?:a|a){8}(?:a|a){8}!", "((a{1,8}){1,8}){1,8}!", "(a+)+$"])
def test_no_regex_can_hang_the_server(tmp_path, monkeypatch, pattern):
    (tmp_path / "a.txt").write_text("a" * 60 + "\n")
    monkeypatch.setattr("codeagent.tools.GREP_SECONDS", 0.5)
    tb = Toolbox(build_index(open_source(str(tmp_path), get_settings()), get_settings(), embedder=HashEmbedder()))
    t0 = time.perf_counter()
    tb.call("grep", {"pattern": pattern})
    assert time.perf_counter() - t0 < 3


@pytest.mark.parametrize("pattern", [r"def\s+\w+\(.*\)\s*:", r"function\s+\w+\s*\([^)]*\)\s*\{", r"(\w+\.)+\w+", r"import\s+.*"])
def test_ordinary_regexes_work(repo, pattern):
    out = Toolbox(repo).call("grep", {"pattern": pattern})
    assert out.get("matches"), out


def test_reformatting_is_not_a_changed_statement():
    fixed = "`login` returns 400 `src/auth.py:14-29`, and it creates a token."
    assert _bare("`login` returns 400 (`src/auth.py:14-29`)") in _bare(fixed) and _bare("It creates a token.") not in _bare("x")


def test_a_template_comment_is_not_a_statement():
    claims = extract_claims("<!--\nPlease describe your change in detail here.\n-->\nIt adds a cache for users.\n")
    assert [c.text for c in claims] == ["It adds a cache for users."]


def test_frameworks_with_a_scope_and_a_bom(tmp_path):
    (tmp_path / "package.json").write_text("\ufeff" + json.dumps(
        {"dependencies": {"@angular/core": "1", "next-auth": "1", "react-native": "1"}, "description": "like express"}), encoding="utf-8")
    from codeagent.profile import build_profile
    idx = build_index(open_source(str(tmp_path), get_settings()), get_settings(), embedder=HashEmbedder())
    assert build_profile(idx)["frameworks"] == ["Angular"]


def test_real_pieces_far_apart_count_and_only_the_proof_is_shown(repo):
    text = "`base_limit` is 2 and is passed to suggest."
    got = judge(repo, text, "supported", "base_limit = 2 + 0 ... suggest(base_limit)", "far.py:1")
    assert got.verdict == "supported" and got.quote.strip() == "base_limit = 2 + 0" and got.evidence["start"] == 1
    assert judge(repo, text, "supported", "base_limit = 2 + 0 ... suggest(base_limit, 3)", "far.py:1").verdict == "unproven"


def test_a_quote_that_was_not_copied_exactly_gets_one_more_chance(repo):
    text = "`is_admin` always returns False (`a.py:1-2`)."
    wrong, right = verdict(quote="def is_admin(user): return False", at="a.py:1"), verdict(quote="return False", at="a.py:2")
    got = check(repo, text, reply(wrong), reply(right))
    assert got.claims[0].verdict == "supported" and got.llm_calls == 2
    assert check(repo, text, reply(wrong), reply(wrong)).claims[0].verdict == "unproven"


def test_lead_ins_are_not_statements_but_their_items_are():
    text = "The full defaults are:\n\n- `limit` is 2\n\nSource: src/a.py:3-9.\n\n**Fast.** It caches every answer.\n"
    assert [c.text for c in extract_claims(text) if not c.source] == ["`limit` is 2", "It caches every answer."]
