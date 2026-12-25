"""Split a Markdown answer (or README, PR description...) into single claims with their citations."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# `path:12`, `path:12-40`, `path:12-14,20`, `path#L12-L40`; not URLs, not host:port
_RANGE = r"\d+(?:\s?[-–]\s?L?\d+)?"
CITATION_RE = re.compile(rf"(?<![\w/.:@-])([\w.@\[][\w./@\[\]()+-]*?)(?::|#L)({_RANGE}(?:,\s?{_RANGE})*)(?![\w:])")
_URL = re.compile(r"https?://\S+")
_FENCE = re.compile(r"^\s*(```+|~~~+)")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$")
_ITEM = re.compile(r"^(\s*)(?:[-*+]|\d+[.)])\s+(.*)$")
_ABBREV = re.compile(r"\b(e\.g|i\.e|etc|vs|cf|approx|no|fig|incl)\.", re.IGNORECASE)
_SENTENCE = re.compile(r"(?<=[.!?;])[)*_\"']*\s+(?=[A-Z`*_\"'(\[])")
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
    context: str = ""  # heading and lead-in, so "It returns 3" can be understood


def parse_citations(text: str) -> list[Citation]:
    """Citations in order of appearance, without duplicates."""
    out: list[Citation] = []
    for m in CITATION_RE.finditer(_URL.sub(lambda u: " " * len(u.group()), text)):
        path = m.group(1)
        looks_like_file = "/" in path or re.search(r"\.[A-Za-z]\w{0,9}$", path) or path in ("Makefile", "Dockerfile")
        if not looks_like_file:
            continue  # `localhost:3000`, `step:2`, `127.0.0.1:80`
        for part in m.group(2).split(","):
            nums = [int(n) for n in re.findall(r"\d+", part)]
            c = Citation(path, nums[0], nums[-1])
            if c not in out:
                out.append(c)
    return out


def _sentences(text: str) -> list[str]:
    keep: list[str] = []

    def mask(m: re.Match) -> str:
        keep.append(m.group())
        return f"\x00{len(keep) - 1}\x00"

    # spans and abbreviations may contain dots that do not end a sentence; \x01 keeps "`" a sentence start
    masked = re.sub(r"`[^`]*`", lambda m: "`" + mask(m), text)
    masked = _ABBREV.sub(mask, masked)
    parts = [p for p in _SENTENCE.split(masked) if p.strip()]
    out = []
    for p in parts:
        p = re.sub(r"`?\x00(\d+)\x00", lambda m: keep[int(m.group(1))], p).strip()
        bare = CITATION_RE.sub("", p)
        if out and not re.search(r"\w{2,}", bare):  # "(`a.py:1-3`)." belongs to the sentence before it
            out[-1] += " " + p
        else:
            out.append(p)
    return out


def _is_claim(text: str) -> bool:
    bare = re.sub(r"[`*_#|()\[\]]", " ", CITATION_RE.sub(" ", text)).strip()
    if bare.endswith("?") or len(re.findall(r"[^\W\d_]{2,}", bare)) < 3:
        return False
    return not re.match(r"(let me|i will|i'll|here is|here are|here's|below is|sure|in summary:?$)\b[^.]*[:.]?$",
                        bare, re.IGNORECASE) or bool(parse_citations(text))


def extract_claims(text: str) -> list[Claim]:
    claims: list[Claim] = []
    lines = text.replace("\r\n", "\n").split("\n")
    heading, lead = "", ""

    def add(parts: list[tuple[str, int]]) -> None:
        """One block (paragraph, list item or table): neighbours share their citations."""
        nonlocal lead
        block: list[Claim] = []
        for part, line in parts:
            if not _is_claim(part):
                cites = parse_citations(part)
                target = block[-1] if block else (claims[-1] if claims else None)
                if cites and target is not None and not re.search(r"\w{3,}", CITATION_RE.sub("", part)):
                    target.nearby += [c for c in cites if c not in target.citations]
                continue
            context = " > ".join(x for x in (heading, lead) if x)
            block.append(Claim(0, part, line, parse_citations(part), [], context))
        inherited = parse_citations(lead) + parse_citations(heading)
        for i, c in enumerate(block):
            if not c.citations:
                after = next((b.citations for b in block[i + 1:] if b.citations), [])
                before = next((b.citations for b in reversed(block[:i]) if b.citations), [])
                c.nearby += [x for x in (after or before or inherited) if x not in c.nearby]
        claims.extend(block)

    i, para, para_line = 0, [], 0

    def flush() -> None:
        nonlocal para, lead
        if para:
            joined = " ".join(p.strip() for p in para)
            add([(s, para_line) for s in _sentences(joined)])
            lead = joined if joined.rstrip(" *_`").endswith(":") else ""
        para = []

    while i < len(lines):
        line = lines[i]
        fence = _FENCE.match(line)
        if fence:
            flush()
            mark = fence.group(1)
            i += 1
            while i < len(lines) and not lines[i].strip().startswith(mark):
                i += 1
        elif not line.strip():
            flush()
        elif line.lstrip().startswith(("<!--", "[![", "![", "<")) and not para:
            pass  # comments, badges, images, raw HTML
        elif m := _HEADING.match(line):
            flush()
            heading, lead = m.group(1), ""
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
                    and not lines[i + 1].lstrip().startswith("|"):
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
            para.append(re.sub(r"^\s*>\s?", "", line))
        i += 1
    flush()
    for n, c in enumerate(claims, 1):
        c.id = n
    return claims
