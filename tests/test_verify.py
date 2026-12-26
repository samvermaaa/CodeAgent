"""The claim checker: splitting text, evidence, and never trusting the judge without proof."""

import json

import pytest
from typer.testing import CliRunner

from codeagent import cli
from codeagent import verify as V
from codeagent.agent import ask
from codeagent.claims import extract_claims, parse_citations
from codeagent.index import get_index
from codeagent.llm import LLMResponse, ScriptedLLM, ToolCall
from codeagent.refs import occurrences
from tests.conftest import HashEmbedder

LOGIN_400 = 'return {"error": "missing user"}, 400'


def verdict(vid=1, v="supported", quote="", at="", **kw):
    return {"id": vid, "check": "because", "verdict": v, "quote": quote, "at": at, "cited_lines_show_it": True,
            "correction": "", **kw}


def reply(*rows):
    return LLMResponse(json.dumps(list(rows)))


def check(index, text, *responses, second_look=False):
    return V.Verifier(index, ScriptedLLM(list(responses)), second_look).check(text)


# ------------------------------------------------------------------------------------------ claims
def test_claims_are_split_with_their_citations():
    text = """# Auth (`src/auth.py:1-9`)

Passwords are hashed with SHA-256 (`src/auth.py:10-12`). Tokens, e.g. session tokens, live in memory. What next?

```python
print("not a claim at all, just code")
```

- `login` returns 400 without a user [src/auth.py:34-35]
- It never logs the password.

| Setting | Value here |
|---|---|
| TTL | 3600 |
"""
    claims = [c for c in extract_claims(text) if not c.source]
    assert [c.text[:12] for c in claims] == ["Passwords ar", "Tokens, e.g.", "`login` retu", "It never log", "| Setting | "]
    assert [str(c) for c in claims[0].citations] == ["src/auth.py:10-12"]
    assert claims[1].citations == [] and str(claims[1].nearby[0]) == "src/auth.py:10-12"
    assert claims[0].line == 3 and claims[2].line == 9


@pytest.mark.parametrize("text, want", [
    ("see a/b.py:3-9, 12", ["a/b.py:3-9", "a/b.py:12"]),
    ("a.go#L10-L20", ["a.go:10-20"]),
    ("localhost:3000 and http://x.dev/a.py:3 and 10.0.0.1:80", []),
    ("app/[id]/page.tsx:4", ["app/[id]/page.tsx:4"]),
])
def test_citation_formats(text, want):
    assert [str(c) for c in parse_citations(text)] == want


# ------------------------------------------------------------------------------------------ verdicts
def test_supported_needs_a_real_quote(index):
    text = "`login` returns 400 when the user is missing (`src/auth.py:31-35`)."
    good = check(index, text, reply(verdict(quote=LOGIN_400, at="src/auth.py:35")))
    assert good.claims[0].verdict == "supported" and good.claims[0].evidence["start"] == 35
    made_up = check(index, text, reply(verdict(quote="raise HTTPError(400)", at="src/auth.py:35")))
    assert made_up.claims[0].verdict == "unproven"


def test_a_docstring_is_not_proof(index):
    text = "`hash_password` returns a salted SHA-256 digest (`src/auth.py:10-12`)."
    r = check(index, text, reply(verdict(quote='"""Return a salted SHA-256 digest of the password."""', at="src/auth.py:11")))
    assert r.claims[0].verdict == "unproven" and "docstring" in r.claims[0].reason


def test_wrong_lines_are_miscited(index):
    text = "`login` returns 400 when the user is missing (`src/auth.py:1-3`)."
    r = check(index, text, reply(verdict(quote=LOGIN_400, at="src/auth.py:35", cited_lines_show_it=False)))
    assert r.claims[0].verdict == "miscited"
    gone = check(index, text.replace("1-3", "900-901"), reply(verdict(quote=LOGIN_400, at="src/auth.py:35")))
    assert gone.claims[0].verdict == "miscited"


def test_contradiction_needs_the_second_look(index):
    text = "`login` returns 401 when the user is missing (`src/auth.py:31-35`)."
    row = verdict(v="contradicted", quote=LOGIN_400, at="src/auth.py:35", correction="It returns 400.")
    read = LLMResponse(None, [ToolCall("t", "read_file", {"path": "src/auth.py", "start": 30, "end": 35})])
    r = check(index, text, reply(row), read, reply(row), second_look=True)
    assert r.claims[0].verdict == "contradicted" and r.claims[0].second_look and r.claims[0].correction
    # the second reviewer never answers: an accusation with one vote is not shown as one
    r = check(index, text, reply(row), LLMResponse("no idea"), second_look=True)
    assert r.claims[0].verdict == "unproven"


def test_missing_and_garbled_verdicts_are_unchecked_not_supported(index):
    r = check(index, "`login` returns 400 when the user is missing.", LLMResponse("oops"), LLMResponse("[{]"))
    assert r.claims[0].verdict == "unchecked"


def test_facts_say_when_nothing_calls_a_function(index):
    pack = V.Pack(extract_claims("`hash_password` runs on every login attempt.")[0], index)
    assert any("no call or reference" in f for f in pack.facts)
    r = check(index, "`hash_password` runs on every login attempt.", reply(verdict(v="contradicted", quote="F1")))
    assert r.claims[0].verdict == "contradicted" and "no call" in r.claims[0].quote


def test_static_mode_reports_broken_citations(index):
    r = V.verify_text("Login is handled here (`src/nope.py:1-3`). Hashing uses SHA-256 (`src/auth.py:10-12`).", index, None)
    assert [c.verdict for c in r.claims] == ["miscited", "unchecked"] and r.llm_calls == 0


@pytest.mark.parametrize("raw", [
    '<think>[{"id": 9}]</think>```json\n[{"id": 1, "verdict": "supported"}]\n```',
    'Here: [{"id": 1, "verdict": "supported"}, {"id": 2, "verd',
    '{"id": 1, "verdict": "supported"}',
])
def test_verdict_json_is_parsed_leniently(raw):
    assert V.parse_json_array(raw)[0]["id"] == 1


# ------------------------------------------------------------------------------------------ agent
def test_a_wrong_answer_is_corrected_before_it_is_final(index):
    bad = verdict(v="contradicted", quote=LOGIN_400, at="src/auth.py:35", correction="It returns 400.")
    llm = ScriptedLLM([
        LLMResponse("`login` returns 401 when the user is missing (`src/auth.py:31-35`)."),
        reply(bad), reply(bad),
        LLMResponse("`login` returns 400 when the user is missing (`src/auth.py:31-35`)."),
        reply(verdict(quote=LOGIN_400, at="src/auth.py:35")),
    ])
    r = ask("What does login return without a user?", index, llm)
    assert "400" in r.answer and r.repaired and r.check["counts"]["supported"] == 1
    assert [e["type"] for e in r.trace].count("answer") == 2


def test_verify_can_be_switched_off(index):
    llm = ScriptedLLM([LLMResponse("`login` returns 401 when the user is missing.")])
    r = ask("q", index, llm, verify=False)
    assert r.check is None and len(llm.calls) == 1


# ------------------------------------------------------------------------------------------ refs, index
def test_occurrences_know_code_from_comments(repo, settings):
    (repo / "src" / "jobs.py").write_text('"""run_check runs daily."""\n# run_check\nNAME = "run_check"\n\n\ndef run_check():\n'
                                          "    return 1\n\n\ndef main():\n    return run_check()\n")
    idx = get_index(str(repo), settings)
    kinds = {(o.line, o.kind) for o in occurrences(idx, "run_check") if o.path == "src/jobs.py"}
    assert kinds == {(1, "comment"), (2, "comment"), (3, "string"), (6, "def"), (11, "call")}


def test_uncommitted_edits_make_a_local_index_stale(repo, settings):
    first = get_index(str(repo), settings)
    assert get_index(str(repo), settings).built_at == first.built_at
    (repo / "src" / "auth.py").write_text("def brand_new_function():\n    return 1\n")
    assert any(s.name == "brand_new_function" for s in get_index(str(repo), settings).symbols)


# ------------------------------------------------------------------------------------------ command line
def test_cli_verify_exit_codes_and_sarif(repo, settings, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_settings", lambda **kw: settings)
    doc = tmp_path / "ANSWER.md"
    doc.write_text("Login is handled here (`src/nope.py:1-3`).\n", encoding="utf-8")
    run = lambda *a: CliRunner().invoke(cli.app, ["verify", str(doc), "-r", str(repo), "--static", *a])  # noqa: E731
    assert run().exit_code == 0
    out = tmp_path / "r.sarif"
    assert run("--format", "sarif", "-o", str(out), "--fail-on", "miscited").exit_code == 1
    result = json.loads(out.read_text(encoding="utf-8"))["runs"][0]["results"][0]
    assert result["ruleId"] == "claim-miscited" and result["locations"][0]["physicalLocation"]["region"]["startLine"] == 1
    assert run("--fail-on", "typo").exit_code == 2


def test_an_index_made_without_embeddings_gets_them_when_asked(repo, settings):
    assert get_index(str(repo), settings, embedder=None).vectors is None
    assert get_index(str(repo), settings, embedder=HashEmbedder()).vectors is not None
    assert get_index(str(repo), settings, embedder=None).vectors is not None  # and they are not thrown away


def test_evidence_follows_a_name_to_its_default(repo, settings):
    (repo / "src" / "suggest.py").write_text("DEFAULT_RETRY_LIMIT = 2\n\n\ndef should_retry(count):\n    \"\"\"Retry a few times.\"\"\"\n"
                                             "    return count < DEFAULT_RETRY_LIMIT\n")
    pack = V.Pack(extract_claims("The default limit for a retry is five (`src/suggest.py:4-6`).")[0], get_index(str(repo), settings))
    assert any("src/suggest.py:1: DEFAULT_RETRY_LIMIT = 2" in f for f in pack.facts)


@pytest.mark.parametrize("line, yes", [("x = 1", True), ("self.x = 1", True), ("const x: number = 1", True), ("x := 1", True),
                                       ("x: 3,", True), ("if x == 1", False), ("x => 1", False), ("f(x)", False), ("a <= x", False)])
def test_lines_that_set_a_value(line, yes):
    assert V._sets("x", line) is yes


def test_without_a_model_long_texts_are_checked_to_the_end(index):
    from codeagent.verify import MAX_CLAIMS, Verifier

    text = "\n\n".join(["`login` is a function."] * (MAX_CLAIMS + 5) + ["`login` calls `sleep` (`src/nowhere.py:3`)."])
    assert [c.verdict for c in Verifier(index, None).check(text).claims][-1] == "miscited"


def test_link_definitions_are_no_statements():
    from codeagent.claims import extract_claims

    text = "Ky retries twice.\n\n[ky]: https://github.com/sindresorhus/ky\n[ci]: https://img.shields.io/x?color=gray&label \"CI status\"\n"
    assert [c.text for c in extract_claims(text)] == ["Ky retries twice."]
    assert len(extract_claims("[Note]: the retry limit is 3.")) == 1
