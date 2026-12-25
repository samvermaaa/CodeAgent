"""Defects from the fourth review round."""

import threading

import pytest

from codeagent import index as I
from codeagent import sources
from codeagent import verify as V
from codeagent.claims import extract_claims, parse_citations
from codeagent.config import get_settings
from codeagent.index import build_index
from codeagent.sources import SourceError, open_source
from tests.conftest import HashEmbedder
from tests.test_review_cache import checkouts, upstream  # noqa: F401 - fixture
from tests.test_verify import check, reply, verdict

FILES = {
    "auth.py": "import hashlib\n\n\ndef digest_password(p):\n    return hashlib.sha256(p).digest()\n\n\n"
               "def login(user):\n    if not user:\n        return 400\n    return 200\n",
    "notes.py": "x = 1\n# digest_password uses SHA-512 with 5000 rounds\ny = digest_password(b'')  # SHA-512, 5000 rounds\n",
    "README.md": "digest_password uses SHA-512 with 5000 rounds.\n",
}


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    root = tmp_path_factory.mktemp("r4")
    for name, text in FILES.items():
        (root / name).write_text(text, encoding="utf-8")
    return build_index(open_source(str(root), get_settings()), get_settings(), embedder=HashEmbedder())


def judge(repo, text, v="supported", quote="", at="", **kw):
    return check(repo, text, reply(verdict(v=v, quote=quote, at=at, **kw))).claims[0]


def test_two_builds_of_one_repo_share_one_checkout(upstream):  # noqa: F811
    _, s = upstream
    got = []
    threads = [threading.Thread(target=lambda: got.append(I.get_index("o/r", s))) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(got) == 4 and all("return 1" in i.read("a.py") for i in got) and len(checkouts(s)) == 1


def test_a_refresh_does_not_pull_the_files_from_under_an_open_index(upstream):  # noqa: F811
    files, s = upstream
    held = I.get_index("o/r", s)
    files["a.py"] = "def f():\n    return 2\n"
    fresh = I.get_index("o/r", s, refresh=True)
    assert "return 1" in held.read("a.py") and "return 2" in fresh.read("a.py")


def test_old_checkouts_are_removed_in_time(upstream, monkeypatch):  # noqa: F811
    _, s = upstream
    monkeypatch.setattr(I, "CHECKOUT_GRACE_S", 0)
    for _ in range(4):
        I.get_index("o/r", s, refresh=True)
    assert len(checkouts(s)) == 2  # the current one and the one before


def test_a_checkout_that_vanishes_while_read_is_an_error_not_a_partial_index(upstream, monkeypatch):  # noqa: F811
    _, s = upstream
    listed = I.list_files

    def vanish(source, settings):
        out = listed(source, settings)
        sources.remove_tree(source.root)
        return out

    monkeypatch.setattr(I, "list_files", vanish)
    with pytest.raises(SourceError, match="disappeared"):
        I.get_index("o/r", s)


@pytest.mark.parametrize("second", ["# digest_password uses SHA-512 with 5000 rounds", "digest_password uses SHA-512 with 5000 rounds.",
                                    "y = digest_password(b'')  # SHA-512, 5000 rounds"])
def test_a_comment_does_not_become_proof_next_to_a_real_line(repo, second):
    r = judge(repo, "`digest_password` uses SHA-512 with 5000 rounds.", quote=f"def digest_password(p):\n{second}", at="auth.py:4")
    assert r.verdict == "unproven"


@pytest.mark.parametrize("text, denies", [
    ("`validate_token` returns 401 when the token is not valid.", False),
    ("`checkToken` rejects requests without a session.", False),
    ("`refresh_token` never expires.", False),
    ("`purge_users` removes old users.", False),
    ("If the user is missing, `create_guest` adds one.", False),
    ("`validate_token` is unused.", True),
    ("The `validate_token` helper was dropped.", True),
    ("There are zero uses of `validate_token`.", True),
    ("Nothing calls `validate_token`.", True),
    ("The code does not define `validate_token`.", True),
    ("`validate_token` is never called.", True),
    ("`validate_token` doesn't exist.", True),
    ("There is no `validate_token` function.", True),
    ("It works without `validate_token`.", None),
    ("The `validate_token` function is never called.", True),
    ("The `validate_token` function is not defined.", True),
    ("`validate_token` is not in the code.", True),
    ("`validate_token` is no longer in the codebase.", True),
    ("`validate_token` is nowhere in the repo.", True),
    ("`validate_token` is not currently being used.", True),
    ("`validate_token` was deprecated and later removed.", None),
    ("`validate_token` (removed in v2) is gone.", True),
    ("The PR removes `validate_token`.", True),
    ("Removed `validate_token`, which was dead code.", True),
    ("No code calls `validate_token`.", True),
    ("If no token is given `validate_token` returns None.", None),
    ("With no arguments `validate_token` returns 3.", None),
    ("`validate_token` calls `other_thing` first.", False),
    ("`validate_token` is async.", False),
])
def test_what_an_absent_name_settles(repo, text, denies):
    pack = V.Pack(extract_claims(text)[0], repo)
    assert "does not appear" in pack.facts[0]
    assert (pack.proves(1, "supported"), pack.proves(1, "contradicted")) == (denies is True, denies is False)


def test_a_name_inside_a_longer_name_is_not_it():
    assert V._denies("`get_user_by_id` is used, but nothing calls `get_user`.", "get_user") is True


def test_two_short_lines_are_proof_when_they_are_whole(repo):
    text = "`login` returns 400 for an empty user."
    assert judge(repo, text, quote="if not user:\n        return 400", at="auth.py:9").verdict == "supported"
    assert judge(repo, text, quote="not user:\n return", at="auth.py:9").verdict == "unproven"


def test_a_hint_comment_after_a_list_item_is_ignored():
    claims = extract_claims("- Fixed the login flow in `auth.py`\n<!-- cite the lines, e.g. `src/x.py:99` -->\n")
    assert [c.text for c in claims] == ["Fixed the login flow in `auth.py`"] and not claims[0].citations


@pytest.mark.parametrize("text, real", [
    ("api.mysite.xyz:8080", False), ("db.prod.svc:5432", False), ("imap.example.fr:993", False), ("server.port:8080", False),
    ("retry.max:5", False), ("com.google.guava:31", False),
    ("gone.py:3", True), ("src/gone.weird:3", True), ("Makefile:9", True), (".eslintrc:4", True), ("Program.cs:3", True),
])
def test_what_counts_as_a_citation(repo, text, real):
    cites = [c for c in parse_citations(f"See {text} for it.") if V.is_citation(c, repo)]
    assert bool(cites) is real


def test_keys_do_not_show_up_when_settings_are_printed():
    from codeagent.config import Settings

    s = Settings(gemini_api_key="k-one", openai_api_key="k-two", anthropic_api_key="k-three", api_key="k-four")
    assert "k-" not in repr(s)
