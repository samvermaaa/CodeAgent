"""Turn a source spec (local path or git URL) into a directory on disk plus the list of files to index."""

from __future__ import annotations

import hashlib
import io
import os
import re
import shutil
import subprocess
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from codeagent.config import Settings
from codeagent.safety import is_ignored, resolve_inside

GITHUB_SHORT = re.compile(r"^(?P<owner>[\w.-]+)/(?P<repo>[\w.-]+)(?:@(?P<ref>[\w./-]+))?$")


class SourceError(ValueError):
    """The source spec is invalid, not allowed, or could not be fetched."""


@dataclass(frozen=True)
class Source:
    spec: str  # what the user typed, normalised
    name: str  # display name, e.g. "pallets/flask"
    root: Path  # directory holding the files
    commit: str | None
    url: str | None  # web URL of the repo, used to build blob links

    @property
    def repo_id(self) -> str:
        return make_repo_id(self.name, self.spec)

    def blob_url(self, path: str, start: int | None = None, end: int | None = None) -> str | None:
        if not (self.url and self.commit and "github.com" in self.url):
            return None
        anchor = f"#L{start}" + (f"-L{end}" if end and end != start else "") if start else ""
        return f"{self.url}/blob/{self.commit}/{path}{anchor}"


def make_repo_id(name: str, spec: str) -> str:
    return re.sub(r"[^\w.-]", "_", name)[:60] + "-" + hashlib.sha1(spec.encode()).hexdigest()[:10]


def describe(spec: str, settings: Settings) -> tuple[str, str]:
    """(normalised spec, display name) without fetching anything; used to find an existing index."""
    if is_remote(spec):
        url, name, ref = parse_remote(spec, settings)
        return (f"{url}@{ref}" if ref else url), name
    root = Path(spec).expanduser().resolve()
    return str(root), root.name


def _git(*args: str, cwd: Path | None = None, timeout: int = 120) -> str:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_LFS_SKIP_SMUDGE": "1"}
    proc = subprocess.run(["git", *args], cwd=cwd, capture_output=True, encoding="utf-8", errors="surrogateescape", timeout=timeout, env=env)
    if proc.returncode != 0:
        raise SourceError(proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "git failed")
    return proc.stdout.strip()


def _has_git() -> bool:
    return shutil.which("git") is not None


def parse_remote(spec: str, settings: Settings) -> tuple[str, str, str | None]:
    """Return (clone_url, display_name, ref) for a remote spec, enforcing the host allowlist."""
    spec = spec.strip()
    m = GITHUB_SHORT.match(spec)
    if m and not spec.startswith((".", "/", "~")) and not Path(spec).exists():
        owner, repo, ref = m["owner"], m["repo"], m["ref"]
        return f"https://github.com/{owner}/{repo.removesuffix('.git')}", f"{owner}/{repo.removesuffix('.git')}", ref
    ref = None
    if "@" in spec.rsplit("/", 1)[-1]:
        spec, ref = spec.rsplit("@", 1)
    if "/tree/" in spec:  # https://github.com/o/r/tree/<ref>
        spec, ref = spec.split("/tree/", 1)
    url = urlparse(spec)
    if url.scheme != "https" or not url.hostname:
        raise SourceError("Only https:// git URLs are supported")
    if url.hostname not in settings.allowed_hosts:
        raise SourceError(f"Host {url.hostname!r} is not allowed (allowed: {', '.join(settings.allowed_hosts)})")
    if url.username or url.password or url.port:
        raise SourceError("Credentials and custom ports are not allowed in source URLs")
    path = url.path.strip("/").removesuffix(".git")
    if path.count("/") < 1:
        raise SourceError("Expected https://host/<owner>/<repo>")
    return f"https://{url.hostname}/{path}", path, ref


def is_remote(spec: str) -> bool:
    return spec.startswith("https://") or (bool(GITHUB_SHORT.match(spec)) and not Path(spec).exists())


def open_source(spec: str, settings: Settings, refresh: bool = False) -> Source:
    """Resolve a spec to files on disk. Remote repos are fetched (shallow) into the cache."""
    if not is_remote(spec):
        if not settings.allow_local_paths:
            raise SourceError("Local paths are disabled on this server; pass a git URL")
        root = Path(spec).expanduser().resolve()
        if not root.is_dir():
            raise SourceError(f"Not a directory: {root}")
        commit = None
        if _has_git() and (root / ".git").exists():
            try:
                commit = _git("rev-parse", "HEAD", cwd=root)
            except SourceError:
                pass
        return Source(spec=str(root), name=root.name, root=root, commit=commit, url=None)

    url, name, ref = parse_remote(spec, settings)
    dest = settings.cache_dir / "sources" / hashlib.sha1(f"{url}@{ref}".encode()).hexdigest()[:16]
    if refresh and dest.exists():
        shutil.rmtree(dest, ignore_errors=True)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        if _has_git():
            args = ["clone", "--depth", "1", "--single-branch", "--no-tags", "-c", "core.symlinks=false"]
            _git(*args, *(["--branch", ref] if ref else []), url, str(tmp), timeout=300)
        elif "github.com" in url:
            _download_github_tarball(url, ref, tmp, settings.max_download_bytes)
        else:
            raise SourceError("git is not installed and the host has no tarball fallback")
        tmp.rename(dest)
    commit = None
    if (dest / ".git").exists():
        commit = _git("rev-parse", "HEAD", cwd=dest)
    elif (dest / ".codeagent-commit").exists():
        commit = (dest / ".codeagent-commit").read_text().strip() or None
    return Source(spec=f"{url}@{ref}" if ref else url, name=name, root=dest, commit=commit, url=url)


def _download_github_tarball(url: str, ref: str | None, dest: Path, max_bytes: int) -> None:
    """No-git fallback (serverless): fetch the codeload tarball and extract it safely."""
    owner_repo = urlparse(url).path.strip("/")
    tar_url = f"https://codeload.github.com/{owner_repo}/tar.gz/{ref or 'HEAD'}"
    req = urllib.request.Request(tar_url, headers={"User-Agent": "codeagent"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 - host is fixed above
            data = resp.read(max_bytes + 1)
    except OSError as exc:
        raise SourceError(f"Could not download {owner_repo}: {exc}") from exc
    if len(data) > max_bytes:
        raise SourceError(f"Repository archive is larger than {max_bytes // 1_000_000} MB")
    dest.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        members = tar.getmembers()  # reads the pax global header too
        # git archive stores the commit id as the pax "comment"; the folder name only carries the ref
        commit = tar.pax_headers.get("comment", "")
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            commit = ""
        for member in members:
            _, _, rel = member.name.partition("/")
            if not rel or not member.isfile() or is_ignored(rel):
                continue
            target = resolve_inside(dest, rel)
            if target is None:  # path traversal inside the archive
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tar.extractfile(member)
            if src is not None:
                target.write_bytes(src.read())
    (dest / ".codeagent-commit").write_text(commit or "")


def list_files(source: Source, settings: Settings) -> list[str]:
    """Repo-relative POSIX paths worth indexing: honours .gitignore, skips vendored/binary/secret files."""
    root = source.root
    rel_paths: list[str]
    if _has_git() and (root / ".git").exists():
        out = _git("ls-files", "-z", "--cached", "--others", "--exclude-standard", cwd=root)
        rel_paths = [p for p in out.split("\0") if p]
    else:
        rel_paths = _walk_with_gitignore(root)
    keep = []
    for rel in sorted(set(rel_paths)):
        if rel == ".codeagent-commit" or is_ignored(rel):
            continue
        full = root / rel
        try:
            if not full.is_file() or full.is_symlink() or full.stat().st_size > settings.max_file_bytes:
                continue
        except OSError:
            continue
        keep.append(rel)
        if len(keep) >= settings.max_files:
            break
    return keep


def _walk_with_gitignore(root: Path) -> list[str]:
    try:
        import pathspec
    except ImportError:  # pragma: no cover
        pathspec = None
    spec = None
    gi = root / ".gitignore"
    if pathspec and gi.exists():
        lines = gi.read_text(errors="replace").splitlines()
        try:
            spec = pathspec.PathSpec.from_lines("gitignore", lines)  # pathspec >= 0.12.2
        except (KeyError, LookupError):
            spec = pathspec.PathSpec.from_lines("gitwildmatch", lines)
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root).as_posix()
        prefix = "" if rel_dir == "." else rel_dir + "/"
        dirnames[:] = [d for d in dirnames if not is_ignored(f"{prefix}{d}/x")]
        for f in filenames:
            rel = prefix + f
            if spec is None or not spec.match_file(rel):
                out.append(rel)
    return out
