from codeagent.chunking import chunk_file, split_lines


def test_every_chunk_is_exactly_its_cited_lines(index):
    """The invariant that makes `path:start-end` citations trustworthy (v1 broke it for 50% of chunks)."""
    assert index.chunks
    for c in index.chunks:
        lines = split_lines(index.read(c.path))
        assert "\n".join(lines[c.start - 1 : c.end]) == c.text, c.id
        assert 1 <= c.start <= c.end <= len(lines)


def _sym(index, qualname):
    return next(s for s in index.symbols if s.qualname == qualname)


def test_python_decorators_and_module_code_are_kept(index):
    login = next(c for c in index.chunks if c.symbol == "login")
    assert login.text.startswith('@app.route("/login"')
    module = [c for c in index.chunks if c.path == "src/auth.py" and c.kind == "module"]
    assert any("TOKEN_TTL_SECONDS = 3600" in c.text for c in module)


def test_symbols_across_languages(index):
    expected = {
        "SessionStore": "class", "SessionStore.create": "method", "hash_password": "function",
        "Button": "function", "ButtonProps": "interface", "formatLabel": "function",
        "RateLimiter": "class", "RateLimiter.allow": "method",
        "Server": "type", "Start": "method", "main": "function",
        "Cache": "struct", "Cache.capacity": "method",
    }
    have = {(s.qualname, s.kind) for s in index.symbols}
    for name, kind in expected.items():
        assert (name, kind) in have, name


def test_leading_doc_comment_is_attached(index):
    button = next(c for c in index.chunks if c.symbol == "Button")
    assert button.text.lstrip().startswith("/**")


def test_complexity_counts_branches(index):
    assert _sym(index, "login").complexity == 2  # one `if`
    assert _sym(index, "hash_password").complexity == 1


def test_large_class_is_split_into_members():
    body = "\n".join(f"        x{i} = {i}" for i in range(30))
    src = "class Big:\n    \"\"\"Doc.\"\"\"\n    LIMIT = 3\n\n" + "\n\n".join(
        f"    def m{j}(self):\n{body}\n        return x0" for j in range(3)) + "\n"
    chunks, symbols = chunk_file("big.py", src, max_lines=40, overlap=5)
    names = {c.symbol for c in chunks}
    assert {"Big.m0", "Big.m1", "Big.m2"} <= names
    header = next(c for c in chunks if c.symbol == "Big")
    assert "LIMIT = 3" in header.text and "def m0" not in header.text
    assert {s.qualname for s in symbols} >= {"Big", "Big.m0", "Big.m2"}


def test_markdown_splits_on_headings(index):
    md = [c for c in index.chunks if c.path == "docs/guide.md"]
    assert [c.symbol for c in md] == ["Sample service", "Authentication", "Caching"]


def test_windows_respect_size_and_cover_file():
    text = "\n".join(f"line {i}" for i in range(1, 251))
    chunks, _ = chunk_file("notes.txt", text, max_lines=60, overlap=10)
    assert all(c.end - c.start + 1 <= 60 for c in chunks)
    covered = set()
    for c in chunks:
        covered.update(range(c.start, c.end + 1))
    assert covered == set(range(1, 251))


def test_crlf_and_unicode_line_numbers_stay_aligned():
    src = "def a():\r\n    return 'é x'\r\n\r\ndef b():\r\n    return 2\r\n"
    chunks, _ = chunk_file("u.py", src)
    b = next(c for c in chunks if c.symbol == "b")
    assert (b.start, b.end) == (4, 5)
