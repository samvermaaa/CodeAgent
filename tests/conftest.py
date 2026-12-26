from __future__ import annotations

import hashlib
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from codeagent.config import Settings
from codeagent.embeddings import Embedder
from codeagent.index import RepoIndex, build_index
from codeagent.llm.base import gate_for
from codeagent.sources import open_source

FIXTURE = Path(__file__).parent / "fixtures" / "sample_repo"
FAKE_AWS = "AKIA" + "Q" * 16  # built at runtime so the repo itself never contains a key-shaped string


@pytest.fixture(autouse=True)
def _open_gates():
    """A refusal in one test must not make the next one wait."""
    gate_for.cache_clear()


class HashEmbedder(Embedder):
    """Deterministic bag-of-words hashing embedder: lets dense/hybrid paths run offline."""

    name = "test:hash"
    dim = 64

    def __init__(self) -> None:
        self.calls = 0
        self.texts = 0

    def embed(self, texts, is_query):
        self.calls += 1
        self.texts += len(texts)
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1  # noqa: S324
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "sample_repo"
    shutil.copytree(FIXTURE, root)
    (root / ".env").write_text("OPENAI_API_KEY=sk-should-never-be-indexed-0123456789abcdef\n")
    (root / "node_modules" / "lib").mkdir(parents=True)
    (root / "node_modules" / "lib" / "index.js").write_text("module.exports = 1;\n")
    (root / "generated").mkdir()
    (root / "generated" / "out.py").write_text("x = 1\n")
    (root / "config").mkdir()
    (root / "config" / "credentials.json").write_text('{"key": "nope"}\n')
    (root / "config" / "settings.py").write_text(
        f'AWS_KEY = "{FAKE_AWS}"\npassword = "hunter2hunter2"\n'
        'def q(cur, uid):\n    cur.execute(f"SELECT * FROM users WHERE id = {{uid}}")\n'
    )
    (root / "logo.png").write_bytes(b"\x89PNG\x00\x00binary")
    return root


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return replace(Settings(), cache_dir=tmp_path / "cache", embedder="none", llm_provider="gemini",
                   gemini_api_key="test-key")


@pytest.fixture
def index(repo: Path, settings: Settings) -> RepoIndex:
    return build_index(open_source(str(repo), settings), settings)
