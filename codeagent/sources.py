"""Turn a source spec (local path or git URL) into a directory on disk plus the list of files to index."""

from __future__ import annotations

import hashlib
import http.client
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
import uuid
import zlib
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote, urlparse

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
        return f"{self.url}/blob/{self.commit}/{quote(path)}{anchor}"


def make_repo_id(name: str, spec: str) -> str:
    return re.sub(r"[^\w.-]", "_", name)[:60] + "-" + hashlib.sha1(spec.encode()).hexdigest()[:10]


def describe(spec: str, settings: Settings) -> tuple[str, str]:
    """(normalised spec, display name) without fetching anything; used to find an existing index."""
    if is_remote(spec):
        url, name, ref = parse_remote(spec, settings)
        return (f"{url}@{ref}" if ref else url), name
    if not settings.allow_local_paths:  # checked here so that an index built earlier cannot be read either
        raise SourceError("Local paths are disabled on this server; pass a git URL")
    root = Path(spec).expanduser().resolve()
    return str(root), root.name


def _git(*args: str, cwd: Path | None = None, timeout: int = 120) -> str:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_LFS_SKIP_SMUDGE": "1", "LC_ALL": "C"}
    # a folder's own .git/config may name a program for git to run on ls-files
    cmd = [_git_path() or "git", "-c", "core.fsmonitor=false", *args]
    try:
        proc = subprocess.run(cmd, cwd=cwd, capture_output=True, encoding="utf-8", errors="surrogateescape",
                              timeout=timeout, env=env)
    except subprocess.TimeoutExpired as exc:
        raise SourceError(f"git took longer than {timeout} seconds") from exc
    if proc.returncode != 0:
        lines = [x.strip() for x in proc.stderr.splitlines() if x.strip()]
        fatal = [x for x in lines if x.startswith(("fatal:", "error:", "remote: "))]
        raise SourceError((fatal or lines or ["git failed"])[0])
    return proc.stdout.strip()


@lru_cache(maxsize=1)
def _git_path() -> str | None:
    """Full path of git; never one lying in the current folder, which Windows would try first."""
    found = shutil.which("git")
    return found if found and Path(found).resolve().parent != Path.cwd().resolve() else None


def _has_git() -> bool:
    return _git_path() is not None


def remove_tree(path: Path) -> None:
    """Delete a folder; git marks its object files read-only, which stops a plain rmtree on Windows."""
    def retry(func, name, _exc) -> None:
        try:
            os.chmod(name, stat.S_IWRITE)
            func(name)
        except OSError:
            pass

    if path.exists():
        shutil.rmtree(path, **{"onexc" if sys.version_info >= (3, 12) else "onerror": retry})


def parse_remote(spec: str, settings: Settings) -> tuple[str, str, str | None]:
    """Return (clone_url, display_name, ref) for a remote spec, enforcing the host allowlist."""
    spec = _with_scheme(spec, settings.allowed_hosts)
    m = GITHUB_SHORT.match(spec)
    if m and not spec.startswith((".", "/", "~")) and not Path(spec).exists():
        owner, repo, ref = m["owner"], m["repo"], m["ref"]
        return f"https://github.com/{owner}/{repo.removesuffix('.git')}", f"{owner}/{repo.removesuffix('.git')}", ref
    ref = None
    spec = spec.split("?", 1)[0].split("#", 1)[0]
    if m := re.match(r"(https://github\.com/[\w.-]+/[\w.-]+)@([\w./-]+)$", spec):  # a ref may hold slashes
        spec, ref = m.groups()
    elif "@" in spec.rsplit("/", 1)[-1]:
        spec, ref = spec.rsplit("@", 1)
    if "/tree/" in spec:  # https://github.com/o/r/tree/<ref>
        spec, ref = spec.split("/tree/", 1)
        ref = ref.strip("/")
    if ref is not None and not re.fullmatch(r"[^\s\-~^:?*\[\\][^\s~^:?*\[\\]*", ref):
        raise SourceError(f"{ref!r} is not a valid branch or tag name")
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
    if url.hostname == "github.com":
        path = "/".join(path.split("/")[:2]).removesuffix(".git")  # drops /issues, /blob/... and the like
    return f"https://{url.hostname}/{path}", path, ref


def _with_scheme(spec: str, hosts: tuple[str, ...] = Settings.allowed_hosts) -> str:
    """`github.com/o/r` and `http://github.com/o/r` mean the https URL."""
    spec = spec.strip()
    bare = re.sub(r"^(https?://)?(www\.)?", "", spec)
    return f"https://{bare}" if bare.split("/", 1)[0] in hosts and not Path(spec).exists() else spec


def is_remote(spec: str) -> bool:
    spec = _with_scheme(spec)
    if spec.startswith((".", "/", "~")):
        return False
    return "://" in spec or (bool(GITHUB_SHORT.match(spec)) and not Path(spec).exists())


def open_source(spec: str, settings: Settings, refresh: bool = False) -> Source:
    """Resolve a spec to files on disk. Remote repos are fetched (shallow) into the cache."""
    if not is_remote(spec):
        if not settings.allow_local_paths:
            raise SourceError("Local paths are disabled on this server; pass a git URL")
        root = Path(spec).expanduser().resolve()
        if not root.is_dir():
            raise SourceError(f"{spec!r} is not a folder here, and not a git URL or owner/repo")
        commit = None
        if _has_git() and (root / ".git").exists():
            try:
                commit = _git("rev-parse", "HEAD", cwd=root)
            except SourceError:
                pass
        return Source(spec=str(root), name=root.name, root=root, commit=commit, url=None)

    url, name, ref = parse_remote(spec, settings)
    # every fetch gets its own folder: an index that is in use keeps the files it was built from
    old = _checkouts(url, ref, settings)
    dest = old[-1] if old and not refresh else _checkout_name(url, ref, settings).with_suffix(f".{uuid.uuid4().hex[:8]}")
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f"{dest.name}.tmp")
        try:
            if _has_git():
                args = ["clone", "--depth", "1", "--single-branch", "--no-tags", "-c", "core.symlinks=false"]
                try:
                    _git(*args, *(["--branch", ref] if ref else []), "--", url, str(tmp), timeout=300)
                except SourceError as exc:
                    raise SourceError(_clone_problem(str(exc), name, ref)) from exc
            elif "github.com" in url:
                _download_github_tarball(url, ref, tmp, settings)
            else:
                raise SourceError("git is not installed and the host has no tarball fallback")
            tmp.rename(dest)
        finally:
            remove_tree(tmp)
    commit = None
    if (dest / ".git").exists():
        try:
            commit = _git("rev-parse", "HEAD", cwd=dest)
        except SourceError:  # no commits: list_files finds nothing and says so
            pass
    elif (dest / ".codeagent-commit").exists():
        commit = (dest / ".codeagent-commit").read_text().strip() or None
    return Source(spec=f"{url}@{ref}" if ref else url, name=name, root=dest, commit=commit, url=url)


def _checkout_name(url: str, ref: str | None, settings: Settings) -> Path:
    return settings.cache_dir / "sources" / hashlib.sha1(f"{url}@{ref}".encode()).hexdigest()[:16]


def _checkouts(url: str, ref: str | None, settings: Settings) -> list[Path]:
    """Finished checkouts of one repo, oldest first."""
    name = _checkout_name(url, ref, settings)
    return sorted((p for p in name.parent.glob(name.name + "*") if p.suffix != ".tmp"), key=lambda p: p.stat().st_mtime)


MAX_CHECKOUTS = 3  # of one repo, however young: a small disk must not fill up with refreshes


def drop_checkouts(spec: str, settings: Settings, keep: Iterable[Path] = (), older_than: float = 0) -> None:
    """Delete the checkouts of a repo, except those in `keep` and those fetched in the last `older_than` seconds:
    another process may be reading them."""
    if is_remote(spec):
        url, _, ref = parse_remote(spec, settings)
        found = _checkouts(url, ref, settings)
        for path in found:
            old = time.time() - path.stat().st_mtime >= older_than or path not in found[-MAX_CHECKOUTS:]
            if path not in keep and old:
                remove_tree(path)


def _clone_problem(message: str, name: str, ref: str | None) -> str:
    low = message.lower()
    if "remote branch" in low or "not found in upstream" in low:
        return f"{name} has no branch or tag named {ref!r}"
    if any(x in low for x in ("not found", "could not read username", "authentication failed", "terminal prompts disabled",
                              "not appear to be a git repo", "access denied")):
        return f"{name} was not found, or it is private"
    return f"Could not fetch {name}: {message.removeprefix('fatal: ')}"


class _Capped:
    """Reads at most `limit` bytes from a response, then refuses."""

    def __init__(self, raw, limit: int, what: str) -> None:
        self.raw, self.left, self.message = raw, limit, f"{what} is larger than {limit // 1_000_000} MB"

    def read(self, size: int = -1) -> bytes:
        data = self.raw.read(size if size >= 0 else self.left + 1)
        self.left -= len(data)
        if self.left < 0:
            raise SourceError(self.message)
        return data


def _download_github_tarball(url: str, ref: str | None, dest: Path, settings: Settings) -> None:
    """No-git fallback (serverless): fetch the codeload tarball and extract it as it arrives, within limits."""
    owner_repo = urlparse(url).path.strip("/")
    tar_url = f"https://codeload.github.com/{quote(owner_repo)}/tar.gz/{quote(ref or 'HEAD')}"
    req = urllib.request.Request(tar_url, headers={"User-Agent": "codeagent"})
    written, commit = 0, ""
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 - host is fixed above
            dest.mkdir(parents=True)
            capped = _Capped(resp, settings.max_download_bytes, "The repository archive")
            with tarfile.open(fileobj=capped, mode="r|gz") as tar:
                for member in tar:
                    if member.offset > 20 * settings.max_download_bytes:  # skipped files still have to be unpacked
                        raise SourceError("The repository is too large when unpacked")
                    _, _, rel = member.name.partition("/")
                    if not rel or not member.isfile() or member.size > settings.max_file_bytes or is_ignored(rel):
                        continue
                    target = resolve_inside(dest, rel)
                    if target is None:  # path traversal inside the archive
                        continue
                    written += member.size
                    if written > settings.max_total_bytes * 2:  # binaries count here but are not indexed
                        raise SourceError(_too_large(settings))
                    src = tar.extractfile(member)
                    if src is not None:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(src.read())
                # git archive stores the commit id as the pax "comment"; the folder name only carries the ref
                commit = tar.pax_headers.get("comment", "")
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise SourceError(f"{owner_repo} was not found, or it is private" + (f", or has no {ref!r}" if ref else "")) from exc
        raise SourceError(f"Could not download {owner_repo}: {exc}") from exc
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError) as exc:
        raise SourceError(f"Could not download {owner_repo}: {exc}") from exc
    except (tarfile.TarError, EOFError, zlib.error) as exc:
        raise SourceError(f"The archive of {owner_repo} arrived damaged; try again") from exc
    (dest / ".codeagent-commit").write_text(commit if re.fullmatch(r"[0-9a-f]{40}", commit) else "")


def _too_large(settings: Settings) -> str:
    return (f"This repository has more than {settings.max_total_bytes // 1_000_000} MB of text, over this server's limit. "
            "Run CodeAgent locally, or raise MAX_TOTAL_BYTES")


def list_files(source: Source, settings: Settings) -> list[str]:
    """Repo-relative POSIX paths worth indexing: honours .gitignore, skips vendored/binary/secret files."""
    root = source.root
    rel_paths: list[str]
    if _has_git() and (root / ".git").exists():
        out = _git("ls-files", "-z", "--cached", "--others", "--exclude-standard", cwd=root)
        rel_paths = [p for p in out.split("\0") if p]
    else:
        rel_paths = _walk_with_gitignore(root)
    keep: list[str] = []
    for rel in sorted(set(rel_paths)):
        if rel == ".codeagent-commit" or is_ignored(rel) or not _is_text(rel):
            continue
        full = root / rel
        try:
            if not full.is_file() or full.is_symlink() or full.stat().st_size > settings.max_file_bytes:
                continue
        except OSError:
            continue
        keep.append(rel)
        if len(keep) > settings.max_files:  # half an index would make "nothing calls this" a lie
            raise SourceError(f"More than {settings.max_files:,} files to index. Raise MAX_FILES, or point at a subfolder")
    return keep


def _is_text(name: str) -> bool:
    """False for file names that are not UTF-8: they cannot be sent as JSON or cited."""
    try:
        name.encode()
    except UnicodeEncodeError:
        return False
    return True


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
