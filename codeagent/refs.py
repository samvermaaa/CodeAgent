"""
Where a name is really used: calls, definitions, imports and other references from the syntax tree,
kept apart from mentions in comments, strings and prose.

"Nothing calls it, only a docstring says so" is a fact this module can state, and a word search can't.
Files are parsed on demand (only those containing the name) and cached on the index.
"""

from __future__ import annotations

import re
import threading
from collections import OrderedDict, defaultdict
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


ORDER = {"def": 0, "call": 1, "ref": 2, "import": 3, "text": 4, "string": 5, "comment": 6}
RANK = {"call": 6, "def": 5, "import": 4, "ref": 3, "string": 2, "comment": 1, "text": 0}
MAX_TREES = 300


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


def _tree(index: RepoIndex, path: str):
    """Syntax tree of a file, or None if its language is not parsed. The latest ones are kept."""
    cache: OrderedDict = index.__dict__.setdefault("_trees", OrderedDict())
    lock = index.__dict__.setdefault("_trees_lock", threading.Lock())
    with lock:
        if path in cache:
            cache.move_to_end(path)
            return cache[path]
    text, parser = index.read(path), _parser(language_for(path))
    tree = parser.parse(text.encode("utf-8", "replace")) if parser is not None and text is not None else None
    with lock:
        cache[path] = tree
        while len(cache) > MAX_TREES:
            cache.popitem(last=False)
    return tree


def _classify(root, start: int, end: int, python: bool) -> str:
    """What the bytes start..end are: a use of the name, part of a comment, or other text such as a string."""
    node = root.descendant_for_byte_range(start, end)
    if node is not None and node.type in IDENTIFIERS and node.end_byte == end and node.end_byte - node.start_byte - (end - start) in (0, 1):
        return _kind(node)  # one byte longer is the # of a private field
    for _ in range(5):  # a comment or docstring is the leaf itself or just above it
        if node is None:
            break
        if "comment" in node.type or (python and _is_docstring(node)):
            return "comment"
        node = node.parent
    return "string"


def occurrences(index: RepoIndex, name: str, limit: int = 400) -> list[Occurrence]:
    """Every line that mentions `name` (whole word), classified. Definitions come first, then calls."""
    ident = re.sub(r"[^\w$]", "", str(name).replace("()", "").split(".")[-1].split("::")[-1])
    if not ident:
        return []
    if ident in (memo := index.__dict__.setdefault("_occ_cache", {})):
        return _details(index, ident, memo[ident][:limit])
    rx = re.compile(rf"(?<![\w$]){re.escape(ident)}(?![\w$])")
    if "_warm" not in index.__dict__:
        index.warm()
        index.__dict__["_warm"] = True
    out: list[tuple[int, bool, str, int, str, str]] = []
    size = len(ident.encode())
    for path in index.files:
        text = index.read(path)
        if text is None or ident not in text:
            continue
        tree = _tree(index, path)
        root, python, ascii_ = tree and tree.root_node, language_for(path) == "python", text.isascii()
        tests = is_test_path(path)
        lines: dict[int, tuple[str, int]] = {}  # line -> (strongest kind on it, where it starts)
        i, pos, at = 1, 0, 0
        for m in rx.finditer(text):
            i += text.count("\n", pos, m.start())
            at = m.start() if ascii_ else at + len(text[pos:m.start()].encode("utf-8", "replace"))
            pos = m.start()
            old = lines.get(i)
            if old and old[0] == "call":
                continue
            kind = "text" if root is None else _classify(root, at, at + size, python)
            if old is None or RANK[kind] > RANK[old[0]]:
                lines[i] = (kind, text.rfind("\n", 0, pos) + 1)
        for i, (kind, start) in lines.items():
            end = text.find("\n", start)
            end = end if end >= 0 else len(text)
            if end - start > 5000:  # minified: the name is there, the line is not worth showing
                out.append((ORDER["text"], tests, path, i, "text", "(a very long line)"))
            else:
                out.append((ORDER[kind], tests, path, i, kind, text[start:min(end, start + 400)].strip()[:200]))
    out.sort()
    memo[ident] = out
    return _details(index, ident, out[:limit])


def _details(index: RepoIndex, ident: str, rows: list[tuple]) -> list[Occurrence]:
    """Adds the enclosing function, only for the rows that are returned: a common name has thousands."""
    spans = index.__dict__.get("_spans")
    if spans is None:
        spans = defaultdict(list)
        for s in index.symbols:
            spans[s.path].append(s)
        index.__dict__["_spans"] = spans
    out = []
    for _, _, path, i, kind, text in rows:
        inner = min((s for s in spans.get(path, ()) if s.start <= i <= s.end), key=lambda s: s.end - s.start, default=None)
        within = inner.qualname if inner and not (kind == "def" and inner.name == ident) else ""
        out.append(Occurrence(path, i, kind, text, within))
    return out


def code_text(index: RepoIndex, path: str) -> str | None:
    """The file with comments and docstrings replaced by spaces, same length and lines. None if it is not parsed."""
    cache = index.__dict__.setdefault("_code_text", {})
    if path in cache:
        return cache[path]
    tree = _tree(index, path)
    if tree is None:
        return None
    src, python = index.read(path).encode("utf-8", "replace"), language_for(path) == "python"
    prose, stack = [], [tree.root_node]
    while stack:
        node = stack.pop()
        if "comment" in node.type or (python and _is_docstring(node)):
            prose.append((node.start_byte, node.end_byte))
        else:
            stack.extend(node.children)
    code, at = [], 0
    for start, end in sorted(prose):
        code.append(src[at:start].decode("utf-8", "replace"))
        code.append(re.sub(r"[^\n]", " ", src[start:end].decode("utf-8", "replace")))
        at = max(at, end)
    code.append(src[at:].decode("utf-8", "replace"))
    cache[path] = "".join(code)
    return cache[path]


def _is_docstring(node) -> bool:
    if node.type != "expression_statement" or node.named_child_count != 1:
        return False
    return node.named_children[0].type in ("string", "concatenated_string")
