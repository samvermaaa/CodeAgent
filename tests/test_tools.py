import pytest

from codeagent.tools import Toolbox, coverage


@pytest.fixture
def tb(index):
    return Toolbox(index)


@pytest.mark.parametrize("path", ["../../etc/passwd", "/etc/passwd", ".env", "config/credentials.json",
                                  "node_modules/lib/index.js", "src/../../outside.py", "C:\\Windows\\win.ini"])
def test_read_file_refuses_unsafe_paths(tb, path):
    assert "error" in tb.call("read_file", {"path": path})


def test_read_file_ranges_are_numbered_and_capped(tb):
    r = tb.call("read_file", {"path": "./src/auth.py", "start_line": 10, "end_line": 12})
    assert r["path"] == "src/auth.py"
    assert r["content"].splitlines()[0].startswith("10| def hash_password")
    assert tb.evidence["src/auth.py"] == [(10, 12)]
    assert "error" in tb.call("read_file", {"path": "src/auth.py", "start_line": 10_000})


def test_grep_and_invalid_regex_fallback(tb):
    r = tb.call("grep", {"pattern": r"router\.get\(", "path_glob": "*.js"})
    assert r["matches"][0]["path"] == "api/routes.js"
    assert tb.call("grep", {"pattern": "(unclosed"})["matches"] == []


def test_symbols_and_references(tb):
    r = tb.call("find_symbol", {"name": "SessionStore.create"})
    assert r["symbols"][0]["path"] == "src/auth.py"
    refs = tb.call("find_references", {"name": "SessionStore"})["references"]
    assert refs and all("class SessionStore" not in ref["text"] for ref in refs)


def test_list_dir_and_overview(tb):
    entries = tb.call("list_dir", {"path": ".", "depth": 1})["entries"]
    assert any(e.startswith("src/") for e in entries)
    overview = tb.call("repo_overview", {})
    assert {"Express", "React"} <= set(overview["frameworks"])
    assert "cmd/server/main.go" in overview["entry_points"]


def test_unknown_tool_and_bad_args_return_errors(tb):
    assert "error" in tb.call("delete_file", {"path": "src/auth.py"})
    assert "error" in tb.call("read_file", {"nope": 1})


def test_shortened_argument_names_are_accepted(tb):
    # seen live: a model called read_file(path=..., start=..., end=...)
    r = tb.call("read_file", {"path": "src/auth.py", "start": 10, "end": 12})
    assert "error" not in r and r["start_line"] == 10 and r["end_line"] == 12


def test_unknown_arguments_are_dropped_and_missing_ones_named(tb):
    r = tb.call("read_file", {"path": "src/auth.py", "start_line": 10, "end_line": 12, "max_lines": 50})
    assert "error" not in r and r["start_line"] == 10
    assert tb.call("read_file", {"start_line": 1}) == {"error": "read_file needs path"}


def test_only_lines_that_were_shown_count_as_evidence(tb):
    tb.call("find_symbol", {"name": "SessionStore"})
    assert coverage((15, 30), tb.evidence["src/auth.py"], tb.index.read("src/auth.py").split("\n")) < 1
    tb.call("read_file", {"path": "src/auth.py", "start": 15, "end": 30})
    assert coverage((15, 30), tb.evidence["src/auth.py"], tb.index.read("src/auth.py").split("\n")) == 1


def test_slow_regexes_are_refused_or_searched_as_text(tb):
    out = tb.call("grep", {"pattern": "(a+)+$"})
    assert out.get("note") or out.get("error")
