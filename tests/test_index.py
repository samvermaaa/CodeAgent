import pytest

from codeagent.index import build_index, get_index, load_index, save_index, tokenize
from codeagent.sources import list_files, open_source
from tests.conftest import HashEmbedder


def test_list_files_skips_ignored_secret_vendored_and_binary(repo, settings):
    files = list_files(open_source(str(repo), settings), settings)
    assert "src/auth.py" in files and "web/components/Button.tsx" in files
    for banned in (".env", "node_modules/lib/index.js", "generated/out.py", "config/credentials.json", "logo.png"):
        assert banned not in files


def test_tokenize_splits_identifiers():
    toks = tokenize("getUserById parse_HTTPResponse")
    assert {"getuserbyid", "user", "id", "http", "response"} <= set(toks)
    assert tokenize("classify") == tokenize("classified") == tokenize("classifier")


def test_bm25_finds_by_meaning_words(index):
    hits = index.search("salted password digest", k=3, mode="bm25")
    assert hits[0].chunk.symbol == "hash_password"


def test_path_prefix_filter(index):
    hits = index.search("cache size", k=5, path_prefix="crates/")
    assert hits and all(h.chunk.path.startswith("crates/") for h in hits)


def test_dense_mode_requires_embeddings(index):
    with pytest.raises(ValueError):
        index.search("x", mode="dense")


def test_hybrid_and_incremental_reembedding(repo, settings):
    emb = HashEmbedder()
    first = build_index(open_source(str(repo), settings), settings, emb)
    assert first.modes == ["bm25", "dense", "hybrid"]
    assert first.search("session token revoke", k=3, mode="hybrid")[0].chunk.path == "src/auth.py"
    embedded_first = emb.texts

    (repo / "docs" / "guide.md").write_text("# Sample service\n\nChanged text only here.\n")
    second = build_index(open_source(str(repo), settings), settings, emb, previous=first)
    changed = [c for c in second.chunks if c.path == "docs/guide.md"]
    assert emb.texts - embedded_first == len(changed)  # only the edited file was re-embedded


def test_save_load_roundtrip(index, settings):
    save_index(index, settings)
    loaded = load_index(settings, index.source.repo_id)
    assert loaded is not None
    assert [c.id for c in loaded.chunks] == [c.id for c in index.chunks]
    assert loaded.files == index.files
    assert get_index(str(index.source.root), settings, embedder=None).source.repo_id == index.source.repo_id
