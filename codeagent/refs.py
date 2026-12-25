"""
Where a name is really used: calls, definitions, imports and other references from the syntax tree,
kept apart from mentions in comments, strings and prose.

"Nothing calls it, only a docstring says so" is a fact this module can state, and a word search can't.
Files are parsed on demand (only those containing the name) and cached on the index.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

from codeagent.chunking import _parser, language_for
from codeagent.index import RepoIndex
from codeagent.profile import is_test_path

IDENTIFIERS = {
    "identifier", "property_identifier", "field_identifier", "type_identifier", "package_identifier",
    "shorthand_property_identifier", "shorthand_property_identifier_pattern", "private_property_identifier",
    "statement_identifier",
}
# parent node type -> the field that holds what is being called
CALLS = {
    "call": ("function",), "call_expression": ("function",), "new_expression": ("constructor",),
    "method_invocation": ("name",), "object_creation_expression": ("type",), "macro_invocation": ("macro",),
    "type_conversion_expression": ("type",),  # how the Go grammar reads `F[int](3)`
    "jsx_self_closing_element": ("name",), "jsx_opening_element": ("name",),
}
MEMBERS = {  # `a.b.name(...)`: the last part is the thing called
    "attribute": "attribute", "member_expression": "property", "selector_expression": "field",
    "field_expression": "field", "scoped_identifier": "name", "generic_function": "function",
    "scoped_type_identifier": "name", "generic_type": None,
    # `f!()` in TypeScript, `F[int](x)` in Go: still a call of f
    "non_null_expression": None, "type_instantiation_expression": None, "index_expression": "operand",
}
IMPORTS = {
    "import_statement", "import_from_statement", "future_import_statement", "import_declaration", "use_declaration",
    "import_specifier", "import_clause", "export_clause",
}
DEFINES = {
    "function_definition", "class_definition", "function_declaration", "generator_function_declaration",
    "class_declaration", "abstract_class_declaration", "method_definition", "method_declaration", "type_spec",
    "type_alias", "function_item", "function_signature_item", "struct_item", "enum_item", "trait_item", "mod_item",
    "macro_definition", "interface_declaration", "enum_declaration", "record_declaration", "constructor_declaration",
    "type_alias_declaration", "function_signature", "method_signature", "abstract_method_signature", "method_elem",
    "variable_declarator", "public_field_definition", "field_definition", "const_item", "static_item",
}


@dataclass(frozen=True)
class Occurrence:
    path: str
    line: int
    kind: str  # call | def | import | ref | comment | string | text (file that is not parsed)
    text: str
    within: str  # enclosing function/class, "" at module level

    def to_dict(self) -> dict:
        return {"path": self.path, "line": self.line, "kind": self.kind, "in": self.within, "text": self.text}


def _kind(node) -> str:
    parent = node.parent
    if parent is None:
        return "ref"
    # climb `obj.name` / `mod::name` as long as the name is its last part
    top = node
    while parent is not None and parent.type in MEMBERS:
        field = MEMBERS[parent.type]
        last = parent.child_by_field_name(field) if field else (parent.named_children or [None])[0]
        if last is None or last.id != top.id:
            break
        top, parent = parent, parent.parent
    if parent is not None:
        for field in CALLS.get(parent.type, ()):
            target = parent.child_by_field_name(field)
            if target is not None and target.id == top.id:
                return "call"
        if parent.type in DEFINES:
            name = parent.child_by_field_name("name")
            if name is not None and name.id == top.id:
                return "def"
    if node.parent is not None and node.parent.type == "token_tree":  # inside a Rust macro there is no call node
        after = node.next_sibling
        if after is not None and after.type == "token_tree" and after.text[:1] == b"(":
            return "call"
    up = node.parent
    for _ in range(6):
        if up is None:
            break
        if up.type in IMPORTS:
            return "import"
        up = up.parent
    return "ref"


def _parse(text: str, lang: str) -> tuple[dict[str, dict[int, str]], str] | None:
    """(name -> {line: strongest kind on that line}, the text with comments and docstrings blanked) from one walk."""
    parser = _parser(lang)
    if parser is None:
        return None
    src = text.encode("utf-8", errors="replace")
    rank = {"call": 3, "def": 2, "import": 1, "ref": 0}
    out: dict[str, dict[int, str]] = defaultdict(dict)
    prose: list[tuple[int, int]] = []
    stack = [parser.parse(src).root_node]
    while stack:
        node = stack.pop()
        if "comment" in node.type or (lang == "python" and _is_docstring(node)):
            prose.append((node.start_byte, node.end_byte))
            continue
        if node.type in IDENTIFIERS:
            name = src[node.start_byte:node.end_byte].decode("utf-8", "replace").lstrip("#")
            line, kind = node.start_point[0] + 1, _kind(node)
            old = out[name].get(line)
            if old is None or rank[kind] > rank[old]:
                out[name][line] = kind
        stack.extend(node.children)
    code, at = [], 0
    for start, end in sorted(prose):
        code.append(src[at:start].decode("utf-8", "replace"))
        code.append(re.sub(r"[^\n]", " ", src[start:end].decode("utf-8", "replace")))
        at = max(at, end)
    code.append(src[at:].decode("utf-8", "replace"))
    return dict(out), "".join(code)


def _parsed(index: RepoIndex, path: str) -> tuple[dict[str, dict[int, str]], str] | None:
    cache = index.__dict__.setdefault("_parsed_cache", {})
    if path not in cache:
        text = index.read(path)
        cache[path] = None if text is None else _parse(text, language_for(path))
    return cache[path]


def occurrences(index: RepoIndex, name: str, limit: int = 400) -> list[Occurrence]:
    """Every line that mentions `name` (whole word), classified. Definitions come first, then calls."""
    ident = re.sub(r"[^\w$]", "", str(name).replace("()", "").split(".")[-1].split("::")[-1])
    if not ident:
        return []
    if ident in (memo := index.__dict__.setdefault("_occ_cache", {})):
        return memo[ident][:limit]
    rx = re.compile(rf"(?<![\w$]){re.escape(ident)}(?![\w$])")
    spans = index.__dict__.get("_spans")
    if spans is None:
        index.warm()
        spans = defaultdict(list)
        for s in index.symbols:
            spans[s.path].append(s)
        index.__dict__["_spans"] = spans
    out: list[Occurrence] = []
    for path in index.files:
        text = index.read(path)
        if text is None or ident not in text:
            continue
        parsed = _parsed(index, path)
        found = parsed[0].get(ident, {}) if parsed else {}
        i, last, pos = 1, 0, 0
        for m in rx.finditer(text):
            i += text.count("\n", pos, m.start())
            pos = m.start()
            if i == last:
                continue
            last = i
            start, end = text.rfind("\n", 0, pos) + 1, text.find("\n", pos)
            line = text[start:end if end >= 0 else len(text)]
            if len(line) > 5000:
                continue
            inner = min((s for s in spans.get(path, ()) if s.start <= i <= s.end), key=lambda s: s.end - s.start, default=None)
            kind = found.get(i)
            if kind is None:
                in_code = parsed is not None and rx.search(parsed[1], start, end if end >= 0 else len(text))
                kind = "text" if parsed is None else "string" if in_code else "comment"
            within = inner.qualname if inner and not (kind == "def" and inner.name == ident) else ""
            out.append(Occurrence(path, i, kind, line.strip()[:200], within))
    order = {"def": 0, "call": 1, "ref": 2, "import": 3, "text": 4, "string": 5, "comment": 6}
    out.sort(key=lambda o: (order[o.kind], is_test_path(o.path), o.path, o.line))
    memo[ident] = out
    return out[:limit]


def code_text(index: RepoIndex, path: str) -> str | None:
    """The file with comments and docstrings replaced by spaces, same length and lines. None if it is not parsed."""
    parsed = _parsed(index, path)
    return parsed[1] if parsed else None


def _is_docstring(node) -> bool:
    if node.type != "expression_statement" or node.named_child_count != 1:
        return False
    return node.named_children[0].type in ("string", "concatenated_string")
