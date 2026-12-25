"""
Symbol-aware chunking.

Code in supported languages is parsed with tree-sitter and split at definition boundaries
(functions, classes, methods, impls...), keeping decorators and leading doc comments. Oversized
classes are split into a header plus their members; module-level code (imports, constants,
route registration) is kept as its own chunks. Everything else is split into line windows.

Every chunk's text is exactly lines [start, end] of its file, so `path:start-end` citations are
valid by construction (tests/test_chunking.py checks this on every chunk).
"""

from __future__ import annotations

import importlib
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import PurePosixPath

LANG_BY_EXT = {
    ".py": "python", ".pyi": "python",
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".ts": "typescript", ".mts": "typescript", ".cts": "typescript", ".tsx": "tsx",
    ".go": "go", ".rs": "rust", ".java": "java",
}
TEXT_KIND_BY_EXT = {
    **dict.fromkeys([".md", ".mdx", ".rst", ".txt", ".adoc"], "doc"),
    **dict.fromkeys([".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".xml", ".env.example"], "config"),
}

_C = {"class", "interface", "impl", "trait", "module", "enum", "struct"}  # kinds that can hold members
DEF_KINDS: dict[str, dict[str, str]] = {
    "python": {"function_definition": "function", "class_definition": "class"},
    "javascript": {
        "function_declaration": "function", "generator_function_declaration": "function",
        "class_declaration": "class", "method_definition": "method",
    },
    "go": {"function_declaration": "function", "method_declaration": "method", "type_declaration": "type"},
    "rust": {
        "function_item": "function", "impl_item": "impl", "struct_item": "struct", "enum_item": "enum",
        "trait_item": "trait", "mod_item": "module", "macro_definition": "macro",
    },
    "java": {
        "class_declaration": "class", "interface_declaration": "interface", "enum_declaration": "enum",
        "record_declaration": "class", "method_declaration": "method", "constructor_declaration": "method",
    },
}
DEF_KINDS["typescript"] = DEF_KINDS["tsx"] = {
    **DEF_KINDS["javascript"],
    "abstract_class_declaration": "class", "interface_declaration": "interface",
    "type_alias_declaration": "type", "enum_declaration": "enum", "function_signature": "function",
    "abstract_method_signature": "method", "internal_module": "module",
}
WRAPPERS = {"decorated_definition", "export_statement"}  # include their lines, take the inner definition
VAR_DECLS = {"lexical_declaration", "variable_declaration"}
FUNC_VALUES = {"arrow_function", "function_expression", "function", "class", "generator_function"}
BRANCH_NODES = {
    "if_statement", "elif_clause", "for_statement", "for_in_statement", "while_statement", "do_statement",
    "switch_case", "case_clause", "expression_case", "type_case", "communication_case", "match_arm",
    "case_statement", "switch_block_statement_group", "catch_clause", "except_clause",
    "conditional_expression", "ternary_expression", "if_expression", "for_expression",
    "while_expression", "loop_expression", "enhanced_for_statement", "boolean_operator",
}

GRAMMARS = {
    "python": ("tree_sitter_python", "language"),
    "javascript": ("tree_sitter_javascript", "language"),
    "typescript": ("tree_sitter_typescript", "language_typescript"),
    "tsx": ("tree_sitter_typescript", "language_tsx"),
    "go": ("tree_sitter_go", "language"),
    "rust": ("tree_sitter_rust", "language"),
    "java": ("tree_sitter_java", "language"),
}


@dataclass
class Chunk:
    path: str
    start: int  # 1-based, inclusive
    end: int
    lang: str
    kind: str  # function | class | method | module | doc | config | code | ...
    symbol: str
    text: str

    @property
    def id(self) -> str:
        return f"{self.path}:{self.start}-{self.end}"

    def search_text(self) -> str:
        """What gets embedded and BM25-indexed: location + symbol give the content context."""
        return f"{self.path}\n{self.symbol}\n{self.text}" if self.symbol else f"{self.path}\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Symbol:
    name: str
    qualname: str
    kind: str
    path: str
    start: int
    end: int
    lang: str
    complexity: int = 1  # 1 + branch points (functions and methods only)

    def to_dict(self) -> dict:
        return asdict(self)


def language_for(path: str) -> str:
    p = PurePosixPath(path)
    return LANG_BY_EXT.get(p.suffix.lower(), p.suffix.lower().lstrip(".") or p.name.lower())


@cache
def _language(lang: str):
    """tree-sitter language, or None when the grammar package is not installed."""
    if lang not in GRAMMARS:
        return None
    try:
        import tree_sitter as ts

        mod_name, fn = GRAMMARS[lang]
        return ts.Language(getattr(importlib.import_module(mod_name), fn)())
    except (ImportError, AttributeError, ValueError):
        return None


def _parser(lang: str):
    """A new parser per call: one parser used by two threads raises 'the parser is already in use'."""
    language = _language(lang)
    if language is None:
        return None
    import tree_sitter as ts

    return ts.Parser(language)


def chunk_file(path: str, text: str, max_lines: int = 60, overlap: int = 8) -> tuple[list[Chunk], list[Symbol]]:
    lang = language_for(path)
    lines = split_lines(text)
    if not any(line.strip() for line in lines):
        return [], []
    parser = _parser(lang)
    if parser is not None:
        try:
            chunks, symbols = _CodeChunker(path, lang, text, lines, max_lines, overlap, parser).run()
            return chunks or list(window_chunks(path, lines, 1, len(lines), max_lines, overlap, lang, "module", "")), symbols
        except RecursionError:  # pathological nesting: fall back to windows
            pass
    kind = TEXT_KIND_BY_EXT.get(PurePosixPath(path).suffix.lower(), "code" if lang in LANG_BY_EXT.values() else "text")
    if kind == "doc" and path.lower().endswith((".md", ".mdx")):
        return _markdown_chunks(path, lines, max_lines, overlap), []
    return list(window_chunks(path, lines, 1, len(lines), max_lines, overlap, lang, kind, "")), []


def split_lines(text: str) -> list[str]:
    """Split on newline only (like tree-sitter and editors), so line numbers agree everywhere."""
    return [line.removesuffix("\r") for line in text.split("\n")]


def window_chunks(path, lines, start, end, max_lines, overlap, lang, kind, symbol, max_chars=4000):
    """Line windows over [start, end] (1-based, inclusive); never cuts a line in half."""
    i = start
    while i <= end:
        j, size = i, 0
        while j <= end and j - i < max_lines and (size == 0 or size + len(lines[j - 1]) <= max_chars):
            size += len(lines[j - 1]) + 1
            j += 1
        body = "\n".join(lines[i - 1 : j - 1])
        if body.strip():
            yield Chunk(path, i, j - 1, lang, kind, symbol, body)
        if j > end:
            break
        i = max(j - overlap, i + 1)


def _markdown_chunks(path: str, lines: list[str], max_lines: int, overlap: int) -> list[Chunk]:
    starts = [i + 1 for i, line in enumerate(lines) if line.startswith("#")] or [1]
    if starts[0] != 1:
        starts.insert(0, 1)
    out: list[Chunk] = []
    for s, e in zip(starts, [*starts[1:], len(lines) + 1]):
        heading = lines[s - 1].lstrip("# ").strip() if lines[s - 1].startswith("#") else ""
        out.extend(window_chunks(path, lines, s, e - 1, max_lines, overlap, "markdown", "doc", heading))
    return out


class _CodeChunker:
    def __init__(self, path, lang, text, lines, max_lines, overlap, parser):
        self.path, self.lang, self.lines = path, lang, lines
        self.max_lines, self.overlap = max_lines, overlap
        self.src = text.encode("utf-8", errors="replace")
        self.tree = parser.parse(self.src)
        self.kinds = DEF_KINDS[lang]
        self.chunks: list[Chunk] = []
        self.symbols: list[Symbol] = []

    def run(self) -> tuple[list[Chunk], list[Symbol]]:
        root = self.tree.root_node
        defs = self._defs_in(root)
        covered: set[int] = set()
        for outer, inner, kind in defs:
            s, e = self._span(outer)
            covered.update(range(s, e + 1))
            self._emit(outer, inner, kind, [])
        self._emit_uncovered(1, len(self.lines), covered, "module", "")
        self.chunks.sort(key=lambda c: (c.start, c.end))
        return self.chunks, self.symbols

    # -- tree walking -------------------------------------------------------------------------
    def _as_def(self, node):
        """Return (inner_node, kind) if node is a definition (possibly wrapped), else None."""
        t = node.type
        if t in WRAPPERS:
            inner = node.child_by_field_name("definition") or node.child_by_field_name("declaration")
            if inner is None:
                return None
            return self._as_def(inner)
        if t in self.kinds:
            return node, self.kinds[t]
        if t in VAR_DECLS and node.parent is not None and node.parent.type in ("program", "export_statement"):
            for d in node.named_children:
                value = d.child_by_field_name("value")
                if d.type == "variable_declarator" and value is not None and value.type in FUNC_VALUES:
                    return node, "class" if value.type == "class" else "function"
        return None

    def _defs_in(self, node):
        """Definitions below node, not descending into definitions themselves."""
        out = []
        for child in node.named_children:
            found = self._as_def(child)
            if found:
                out.append((child, found[0], found[1]))
            elif child.type not in ("string", "comment", "template_string"):
                out.extend(self._defs_in(child))
        return out

    def _name(self, node) -> str:
        n = node.child_by_field_name("name")
        if n is None and node.type == "impl_item":
            n = node.child_by_field_name("type")
        if n is None and node.type == "type_declaration":
            spec = next((c for c in node.named_children if c.type in ("type_spec", "type_alias")), None)
            n = spec.child_by_field_name("name") if spec else None
        if n is None and node.type in VAR_DECLS:
            decl = next((c for c in node.named_children if c.type == "variable_declarator"), None)
            n = decl.child_by_field_name("name") if decl else None
        return self.src[n.start_byte : n.end_byte].decode("utf-8", "replace") if n is not None else "<anonymous>"

    def _span(self, outer) -> tuple[int, int]:
        """Lines of a definition, including directly preceding comments (docblocks, JSDoc)."""
        start = outer.start_point[0] + 1
        prev = outer.prev_named_sibling
        while prev is not None and prev.type == "comment" and prev.end_point[0] + 1 >= start - 1:
            start = prev.start_point[0] + 1
            prev = prev.prev_named_sibling
        end = outer.end_point[0] + 1
        if outer.end_point[1] == 0 and end > start:  # node ends at column 0 of the next line
            end -= 1
        return start, end

    def _complexity(self, node) -> int:
        count, stack = 1, list(node.named_children)
        while stack:
            n = stack.pop()
            if n.type in BRANCH_NODES:
                count += 1
            elif n.type == "binary_expression":
                op = n.child_by_field_name("operator")
                if op is not None and op.type in ("&&", "||", "??"):
                    count += 1
            if self._as_def(n) is None or n.type in VAR_DECLS:  # nested defs count on their own
                stack.extend(n.named_children)
        return count

    # -- emitting -------------------------------------------------------------------------------
    def _emit(self, outer, inner, kind, scope: list[str]) -> None:
        name = self._name(inner)
        qual = ".".join([*scope, name])
        start, end = self._span(outer)
        is_func = kind in ("function", "method")
        if is_func and scope and kind == "function":
            kind = "method"
        self.symbols.append(Symbol(name, qual, kind, self.path, start, end, self.lang,
                                   self._complexity(inner) if is_func else 1))
        children = self._defs_in(inner) if kind in _C or inner.type == "type_declaration" else []
        if not is_func:  # members of small containers still go in the symbol table
            for c_outer, c_inner, c_kind in children:
                if end - start + 1 <= self.max_lines:
                    self._symbol_only(c_outer, c_inner, c_kind, [*scope, name])
        if end - start + 1 <= self.max_lines:
            self.chunks.append(Chunk(self.path, start, end, self.lang, kind, qual, self._text(start, end)))
            return
        if children:
            covered: set[int] = set()
            for c_outer, c_inner, c_kind in children:
                cs, ce = self._span(c_outer)
                covered.update(range(cs, ce + 1))
                self._emit(c_outer, c_inner, c_kind, [*scope, name])
            self._emit_uncovered(start, end, covered, kind, qual)  # class header, fields, gaps
            return
        self.chunks.extend(window_chunks(self.path, self.lines, start, end, self.max_lines, self.overlap,
                                         self.lang, kind, qual))

    def _symbol_only(self, outer, inner, kind, scope):
        name = self._name(inner)
        start, end = self._span(outer)
        if kind == "function":
            kind = "method"
        self.symbols.append(Symbol(name, ".".join([*scope, name]), kind, self.path, start, end, self.lang,
                                   self._complexity(inner) if kind in ("function", "method") else 1))

    def _emit_uncovered(self, start, end, covered, kind, symbol):
        run: list[int] = []
        for ln in [*range(start, end + 1), None]:
            if ln is not None and ln not in covered:
                run.append(ln)
                continue
            if run:
                body = [self.lines[i - 1] for i in run]
                meaningful = [b for b in body if b.strip()]
                if len(meaningful) >= 2 or sum(len(b.strip()) for b in meaningful) >= 40:
                    s = next(i for i in run if self.lines[i - 1].strip())
                    e = max(i for i in run if self.lines[i - 1].strip())
                    self.chunks.extend(window_chunks(self.path, self.lines, s, e, self.max_lines, self.overlap,
                                                     self.lang, kind, symbol))
                run = []

    def _text(self, start: int, end: int) -> str:
        return "\n".join(self.lines[start - 1 : end])
