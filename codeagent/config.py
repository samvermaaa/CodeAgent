"""Runtime settings, read once from the environment, ~/.config/codeagent/.env and this package's own .env."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

try:  # optional: python-dotenv is a dev convenience, not a runtime requirement
    from dotenv import load_dotenv

    # Never the current folder: that is usually the repo being examined, and its .env could point
    # OPENAI_BASE_URL at someone else's server and collect the user's key.
    load_dotenv(Path.home() / ".config" / "codeagent" / ".env")
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:  # pragma: no cover
    pass

DEFAULT_MODELS = {
    "gemini": "gemini-3.5-flash-lite",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-haiku-5-5",
}
OPENAI_URL = "https://api.openai.com/v1"


def _default_cache() -> Path:
    if os.getenv("VERCEL"):  # serverless: only /tmp is writable
        return Path("/tmp/codeagent")  # noqa: S108 - per-instance sandbox, nothing shared
    return Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")) / "codeagent"


def _int(name: str, default: int) -> int:
    raw = (os.getenv(name) or "").strip().replace("_", "")
    try:
        return int(raw) if raw else default
    except ValueError:
        raise SystemExit(f"{name} must be a whole number, not {raw!r}") from None


def _params(name: str) -> dict:
    raw = (os.getenv(name) or "").strip()
    try:
        value = json.loads(raw or "{}")
    except ValueError:
        value = None
    if not isinstance(value, dict):
        raise SystemExit(f"{name} must be a JSON object, not {raw!r}")
    return value


@dataclass(frozen=True)
class Settings:
    llm_provider: str = "gemini"
    llm_model: str = ""
    gemini_api_key: str = field(default="", repr=False)
    openai_api_key: str = field(default="", repr=False)
    openai_base_url: str | None = None
    anthropic_api_key: str = field(default="", repr=False)
    check_params: dict = field(default_factory=dict, hash=False)  # extra request fields for claim checking (openai provider)
    embedder: str = "auto"  # auto | none | local | openai | gemini
    embedding_model: str = ""
    cache_dir: Path = field(default_factory=_default_cache)
    max_file_bytes: int = 400_000
    max_files: int = 15_000
    max_download_bytes: int = 60_000_000
    max_total_bytes: int = 200_000_000  # text of one repo; more is refused, never silently cut
    max_cached_repos: int = 0  # fetched repos kept on disk by the HTTP API; 0 keeps all
    chunk_lines: int = 60
    chunk_overlap: int = 8
    top_k: int = 8
    max_steps: int = 8
    allow_local_paths: bool = True
    allowed_hosts: tuple[str, ...] = ("github.com", "gitlab.com", "bitbucket.org", "codeberg.org")
    api_key: str = field(default="", repr=False)  # if set, the HTTP API requires `Authorization: Bearer <api_key>`

    @property
    def model(self) -> str:
        return self.llm_model or DEFAULT_MODELS.get(self.llm_provider, "")

    def with_llm(self, provider: str | None, api_key: str | None, model: str | None = None) -> Settings:
        """Copy with a per-request provider/key (bring-your-own-key in the hosted demo)."""
        if not provider:
            return self
        changes: dict = {"llm_provider": provider, "llm_model": model or "", "check_params": {}}  # made for the server's model
        if api_key:
            changes[f"{provider}_api_key"] = api_key
            if provider == "openai":  # a caller's key must not go to the server's endpoint (None would: SDK env fallback)
                changes["openai_base_url"] = OPENAI_URL
        return replace(self, **changes)

    @classmethod
    def from_env(cls) -> Settings:
        provider = os.getenv("LLM_PROVIDER", "gemini").lower()
        legacy_model = os.getenv(f"{provider.upper()}_MODEL", "")  # v1 used GEMINI_MODEL / OPENAI_MODEL
        return cls(
            llm_provider=provider,
            llm_model=os.getenv("LLM_MODEL", legacy_model),
            gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
            openai_api_key=os.getenv("OPENAI_API_KEY", ""),
            openai_base_url=os.getenv("OPENAI_BASE_URL") or None,
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", ""),
            check_params=_params("LLM_CHECK_PARAMS"),
            embedder=os.getenv("EMBEDDER", "auto").lower(),
            embedding_model=os.getenv("EMBEDDING_MODEL", ""),
            cache_dir=Path(os.getenv("CODEAGENT_CACHE", str(_default_cache()))).expanduser(),
            max_file_bytes=_int("MAX_FILE_BYTES", 400_000),
            max_files=_int("MAX_FILES", 15_000),
            max_download_bytes=_int("MAX_DOWNLOAD_BYTES", 60_000_000),
            max_total_bytes=_int("MAX_TOTAL_BYTES", 20_000_000 if os.getenv("VERCEL") else 200_000_000),
            max_cached_repos=_int("MAX_CACHED_REPOS", 6 if os.getenv("VERCEL") else 0),
            chunk_lines=_int("CHUNK_LINES", 60),
            chunk_overlap=_int("CHUNK_OVERLAP_LINES", 8),
            top_k=_int("TOP_K", 8),
            max_steps=_int("MAX_STEPS", 8),
            allow_local_paths=os.getenv("ALLOW_LOCAL_PATHS", "0" if os.getenv("VERCEL") else "1") == "1",
            api_key=os.getenv("CODEAGENT_API_KEY", ""),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()
