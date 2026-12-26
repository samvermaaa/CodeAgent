"""Split a Markdown answer (or README, PR description...) into single claims with their citations."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

# `path:12`, `path:12-40`, `path:12-14, 20`, `path:L12-L40`, `path#L12-L40`, `path:12:5` (line:column).
# Only the line part is a regex; the path is read backwards from it, so no input makes this quadratic.
_RANGE = r"\d{1,7}(?:\s?[-–]\s?L?\d{1,7})?"
_LINES = re.compile(rf"(?::L?|#L)({_RANGE}(?:,\s?{_RANGE}(?!\d|\s+[a-z]))*)(?::\d{{1,4}})?(?!\w|:\w|\s?[-–]\d)")
# "`a.py` line 12", "a.py, lines 3-9", "a.py (L12)"
_SAID_LINES = re.compile(rf"(?:,?[ \t]{{1,3}}|[ \t]?\()(?:lines?[ \t]|L)({_RANGE}(?:,\s?{_RANGE}(?!\d|\s+[a-z]))*)(?!\w|\.\d)")
_PATH_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_./@[]()+-$~")
_HOST = re.compile(r"^(?:[\w-]+\.)+(?:com|org|net|io|dev|ai|app|co|cloud|local|internal|co\.[a-z]{2})$|^[\d.]+$|^localhost$", re.IGNORECASE)
_BARE_FILES = frozenset("Makefile Dockerfile Jenkinsfile Procfile Gemfile Rakefile LICENSE".split())
_URL = re.compile(r"https?://\S+")
_FENCE = re.compile(r"^\s*(`{3,}(?=[^`]*$)|~{3,})")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.*)$")
_ITEM = re.compile(r"^(\s*)(?:[-*+•]|\d+[.)])\s+(.*)$")
_LINK_TARGET = re.compile(r"^\s{0,3}\[[^\]]+\]:\s*\S+(?:\s+[\"'(].*)?$")  # [ky]: https://github.com/sindresorhus/ky
_QUOTED = re.compile(r"^(?:\s{0,3}>\s?)+")
_ABBREV = re.compile(r"\b(e\.g|i\.e|etc(?!\.\s+[A-Z`])|vs|cf|approx|no|fig|incl)\.", re.IGNORECASE)
_SENTENCE = re.compile(r"(?<=[.!?;])[)*_\"']*\s+(?=\S)|(?<=[。！？।])\s*(?=\S)")
MAX_TABLE_ROWS = 14


@dataclass(frozen=True)
class Citation:
    path: str
    start: int
    end: int

    def __str__(self) -> str:
        return f"{self.path}:{self.start}" + (f"-{self.end}" if self.end != self.start else "")


@dataclass
class Claim:
    id: int
    text: str
    line: int  # 1-based line in the checked text
    citations: list[Citation] = field(default_factory=list)  # written with this claim
    nearby: list[Citation] = field(default_factory=list)  # from the heading or a neighbouring sentence
    source: bool = False  # only "Source: a.py:3" on its own: nothing to judge, but the file must exist
    context: str = ""  # heading and lead-in, so "It returns 3" can be understood


def _find_citations(text: str) -> list[tuple[int, int, str, str]]:
    """(start, end, path, line ranges) of every citation in the text."""
    text = _URL.sub(lambda u: " " * len(u.group()), text)
    out = []
    for m in sorted([*_LINES.finditer(text), *_SAID_LINES.finditer(text)], key=lambda m: m.start()):
        end = m.start() - (text[m.start() - 1:m.start()] == "`")  # `src/a.py`:12
        i = end
        while i > 0 and end - i < 200 and text[i - 1] in _PATH_CHARS:
            i -= 1
        if i > 1 and text[i - 1] == ":" and text[i - 2].isalpha() and (i == 2 or not text[i - 3].isalnum()):
            i -= 2  # a Windows drive
        elif i > 0 and (text[i - 1].isalnum() or text[i - 1] == ":"):
            continue  # the tail of something longer
        raw = text[i:end]
        # `[src/a.py`, `(see(src/a.py`, `[a.py](src/a.py`: the path starts after the last bracket left open
        opened: list[int] = []
        begin = 0
        for k, ch in enumerate(raw):
            if ch in "[(":
                opened.append(k)
            elif ch in "])":
                if opened:
                    opened.pop()
                else:
                    begin = k + 1
        begin = max(begin, opened[-1] + 1 if opened else 0)
        path = raw[begin:].lstrip("-+")
        if path.startswith("(") and path.endswith(")"):  # [a.py](src/a.py):12
            path = path[1:-1]
        name = path.rsplit("/", 1)[-1]
        first = path.split("/", 1)[0]
        is_file = bool(re.search(r"\.[A-Za-z]\w{0,9}$", name)) or name in _BARE_FILES or ("/" in path and bool(name))
        if is_file and not _HOST.match(first):
            out.append((end - len(path) - (raw[-1:] == ")" and path[-1:] != ")"), m.end(), path, m.group(1)))
    return out


def strip_citations(text: str, by: str = "") -> str:
    for start, end, _, _ in reversed(_find_citations(text)):
        text = text[:start] + by + text[end:]
    return text


def parse_citations(text: str) -> list[Citation]:
    """Citations in order of appearance, without duplicates."""
    out: list[Citation] = []
    for _, _, path, ranges in _find_citations(text):
        for part in ranges.split(","):
            nums = [int(n) for n in re.findall(r"\d+", part)]
            c = Citation(path, nums[0], nums[-1])
            if c not in out:
                out.append(c)
    return out


def _starts_sentence(ch: str) -> bool:
    """A capital, a letter of a script without capitals, a symbol such as an emoji, or an opening mark."""
    return ch in "`*_\"'([" or (ch.isalpha() and not ch.islower()) or unicodedata.category(ch) == "So"


def _sentences(text: str) -> list[str]:
    keep: list[str] = []

    def mask(m: re.Match) -> str:
        keep.append(m.group())
        return f"\x00{len(keep) - 1}\x00"

    # spans and abbreviations may contain dots that do not end a sentence; \x01 keeps "`" a sentence start
    masked = re.sub(r"`[^`]*`", lambda m: "`" + mask(m), text)
    masked = _ABBREV.sub(mask, masked)
    parts, pos = [], 0
    for m in _SENTENCE.finditer(masked):
        if not _starts_sentence(masked[m.end()]):
            continue
        part, pos = masked[pos:m.start()].strip(), m.end()
        # "**Bold lead-in.** The rest": the split took the closing stars, so the opening ones go too
        parts.append(part[2:] if "**" in m.group() and part.startswith("**") and part.count("**") % 2 else part)
    parts.append(masked[pos:])
    out = []
    for p in filter(str.strip, parts):
        p = re.sub(r"`?\x00(\d+)\x00", lambda m: keep[int(m.group(1))], p).strip()
        bare = strip_citations(p)
        if out and not re.search(r"\w{2,}", bare):  # "(`a.py:1-3`)." belongs to the sentence before it
            out[-1] += " " + p
        else:
            out.append(p)
    return out


_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


def _is_source(text: str) -> bool:
    """Only a label and citations, "Source: `a.py:3`": it belongs to the statement before it."""
    return bool(parse_citations(text)) and bool(re.fullmatch(r"\W*\w+:\W*", strip_citations(text, " ")))


def _introduces(text: str) -> bool:
    """"The defaults are:" says nothing itself when a list follows."""
    return text.rstrip(" *_").endswith(":") and not re.search(r"`|\d", text)


def _is_claim(text: str) -> bool:
    cites = parse_citations(text)
    prose = strip_citations(text, " ")
    outside = re.sub(r"`[^`]*`", " ", prose)
    bare = re.sub(r"[`*_#|()\[\]]", " ", prose).strip()
    if bare.endswith("?") or _is_source(text):
        return False
    words = len(re.findall(r"[^\W\d_]{2,}", bare))
    # "`login` returns `401`" and "Timeout is 30" are short, and exactly what is worth checking
    concrete = bool(cites) or "`" in prose or bool(re.search(r"\d", bare))
    verb = bool(re.search(r"[^\W\d_]{2,}", outside))
    if not (words >= 3 or (concrete and verb and words >= 1) or len(_CJK.findall(bare)) >= 4):
        return False
    return bool(cites) or not re.match(
        r"(let me|i will|i'll|here is|here are|here's|below is|sure|in summary:?$)\b[^.]*[:.]?$", bare, re.IGNORECASE)


def extract_claims(text: str) -> list[Claim]:
    claims: list[Claim] = []
    lines = [_QUOTED.sub("", x) for x in text.replace("\x00", " ").replace("\r\n", "\n").split("\n")]
    heading, lead = "", ""

    def add(parts: list[tuple[str, int]]) -> None:
        """One block (paragraph, list item or table): neighbours share their citations."""
        nonlocal lead, intro
        block: list[Claim] = []
        for part, line in parts:
            if not _is_claim(part):
                cites = parse_citations(part)
                target = block[-1] if block else (claims[-1] if claims else None)
                if _is_source(part):
                    if block:  # in the same paragraph, right behind the statement
                        target.citations += [c for c in cites if c not in target.citations]
                    else:  # above or below what it is about? Unclear, so it only helps to find the code
                        if target is not None:
                            target.nearby += [c for c in cites if c not in target.nearby]
                        claims.append(Claim(0, part, line, cites, source=True))
                elif cites and target is not None and not re.search(r"\w{3,}", strip_citations(part)):
                    target.nearby += [c for c in cites if c not in target.citations]
                if cites and not _is_source(part) and not re.search(r"\w{3,}", strip_citations(part)):
                    claims.append(Claim(0, part, line, cites, source=True))
                continue
            context = " > ".join(x for x in (heading, lead) if x)
            block.append(Claim(0, part, line, parse_citations(part), context=context))
        inherited = parse_citations(lead) + parse_citations(heading)
        for i, c in enumerate(block):
            if not c.citations:
                after = next((b.citations for b in block[i + 1:] if b.citations), [])
                before = next((b.citations for b in reversed(block[:i]) if b.citations), [])
                c.nearby += [x for x in (after or before or inherited) if x not in c.nearby]
        if block and intro is not None:
            claims[:] = [c for c in claims if c is not intro]
        intro = None
        claims.extend(block)
        if block and _introduces(block[-1].text):
            intro = block[-1]

    i, para, para_line = 0, [], 0
    intro: Claim | None = None  # dropped once the list after it makes a statement

    def flush() -> None:
        nonlocal para, lead, intro
        if para:
            intro = None
            joined = " ".join(p.strip() for p in para)
            add([(s, para_line) for s in _sentences(joined)])
            lead = joined if joined.rstrip(" *_`").endswith(":") else ""
        para = []

    while i < len(lines):
        line = lines[i]
        fence = _FENCE.match(line)
        if fence:
            flush()
            intro = None
            mark = fence.group(1)
            i += 1
            while i < len(lines) and not lines[i].strip().startswith(mark):
                i += 1
        elif not line.strip():
            flush()
        elif line.lstrip().startswith("<!--"):  # a comment, often a template's hints, up to its end
            flush()
            while "-->" not in lines[i] and any("-->" in x for x in lines[i + 1:i + 200]):
                i += 1
        elif line.lstrip().startswith(("[![", "![", "<")) and not para:
            pass  # comments, badges, images, raw HTML
        elif not para and _LINK_TARGET.match(line) and not parse_citations(line):
            pass
        elif m := _HEADING.match(line):
            flush()
            heading, lead = m.group(1).rstrip(" \t#"), ""
            if cites := parse_citations(heading):
                claims.append(Claim(0, heading, i + 1, cites, source=True))
        elif line.lstrip().startswith("|"):
            flush()
            rows, start = [], i + 1
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                rows.append(lines[i].strip())
                i += 1
            i -= 1
            head, body = rows[:2], rows[2:]
            if len(rows) < 3 or not re.fullmatch(r"[|\s:-]+", rows[1]):
                head, body = [], rows
            for k in range(0, len(body), MAX_TABLE_ROWS):
                add([("\n".join([*head, *body[k:k + MAX_TABLE_ROWS]]), start)])
        elif m := _ITEM.match(line):
            keep_lead = lead or (" ".join(p.strip() for p in para) if para and para[-1].rstrip(" *_").endswith(":") else "")
            flush()
            lead = keep_lead
            item, start, indent = [m.group(2)], i + 1, len(m.group(1))
            while i + 1 < len(lines) and lines[i + 1].strip() and not _ITEM.match(lines[i + 1]) \
                    and not _FENCE.match(lines[i + 1]) and not _HEADING.match(lines[i + 1]) \
                    and not lines[i + 1].lstrip().startswith(("|", "<!--")):
                i += 1
                item.append(lines[i].strip())
            add([(s, start) for s in _sentences(" ".join(item))])
            if not indent and i + 1 < len(lines) and not lines[i + 1].strip():
                nxt = next((x for x in lines[i + 1:] if x.strip()), "")
                if not _ITEM.match(nxt):
                    lead = ""
        else:
            if not para:
                para_line = i + 1
            para.append(line)
        i += 1
    flush()
    for n, c in enumerate(claims, 1):
        c.id = n
    return claims
