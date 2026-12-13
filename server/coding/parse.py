"""Parses source files with tree-sitter: what each defines and the words in it.

Run as a script it is the graph's worker: it reads a folder and file names,
each ended by a NUL, and writes what parse_file gives for them, marshalled in
batches. It imports nothing of the server's, so it starts fast."""

import marshal
import os
import re
import stat
import sys

import tree_sitter
import tree_sitter_go
import tree_sitter_python
import tree_sitter_typescript

MAX_FILE_BYTES = 1 << 20
_BATCH = 64
_WORD = re.compile(rb"[A-Za-z_$][A-Za-z0-9_$]*|[^\x00-\x7f]+")

_GO = """
(function_declaration name: (identifier) @name)
(method_declaration name: (field_identifier) @name)
(method_elem name: (field_identifier) @name)
(type_spec name: (type_identifier) @name)
(type_alias name: (type_identifier) @name)
(source_file (const_declaration (const_spec name: (identifier) @name)))
(source_file (var_declaration (var_spec name: (identifier) @name)))
(source_file (var_declaration (var_spec_list (var_spec name: (identifier) @name))))
"""
_TYPESCRIPT = """
(function_declaration name: (identifier) @name)
(generator_function_declaration name: (identifier) @name)
(class_declaration name: (type_identifier) @name)
(abstract_class_declaration name: (type_identifier) @name)
(interface_declaration name: (type_identifier) @name)
(type_alias_declaration name: (type_identifier) @name)
(enum_declaration name: (identifier) @name)
(method_definition name: (property_identifier) @name)
(method_signature name: (property_identifier) @name)
(variable_declarator name: (identifier) @name value: (arrow_function))
(variable_declarator name: (identifier) @name value: (function_expression))
(program (lexical_declaration (variable_declarator name: (identifier) @name)))
(program (export_statement
  (lexical_declaration (variable_declarator name: (identifier) @name))))
"""
_PYTHON = """
(function_definition name: (identifier) @name)
(class_definition name: (identifier) @name)
(module (expression_statement (assignment left: (identifier) @name)))
"""
_GRAMMARS = {
    "go": (tree_sitter_go.language, _GO),
    "typescript": (tree_sitter_typescript.language_typescript, _TYPESCRIPT),
    # Its grammar reads JavaScript too, with JSX or without.
    "tsx": (tree_sitter_typescript.language_tsx, _TYPESCRIPT),
    "python": (tree_sitter_python.language, _PYTHON),
}
LANGUAGES = {
    ".go": "go",
    ".ts": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".tsx": "tsx",
    ".js": "tsx",
    ".jsx": "tsx",
    ".mjs": "tsx",
    ".cjs": "tsx",
    ".py": "python",
    ".pyi": "python",
}
_KINDS = {
    "method_declaration": "method",
    "method_definition": "method",
    "method_elem": "interface method",
    "method_signature": "interface method",
    "type_spec": "type",
    "type_alias": "type",
    "type_alias_declaration": "type",
    "class_declaration": "class",
    "abstract_class_declaration": "class",
    "class_definition": "class",
    "interface_declaration": "interface",
    "enum_declaration": "enum",
    "const_spec": "constant",
    "var_spec": "variable",
    "variable_declarator": "variable",
    "assignment": "variable",
}
_loaded = {}


def language_of(path):
    return LANGUAGES.get(os.path.splitext(path)[1].lower())


def _tools(language):
    if language not in _loaded:
        grammar, query = _GRAMMARS[language]
        grammar = tree_sitter.Language(grammar())
        _loaded[language] = grammar, tree_sitter.Query(grammar, query)
    return _loaded[language]


def tree_of(language, source):
    # A parser is not shared: threads of the server parse at once.
    return tree_sitter.Parser(_tools(language)[0]).parse(source)


def _text(node):
    return node.text.decode("utf-8", "replace")


def definitions(language, source):
    """What `source` defines, in order: (name, kind, first line, last line)."""
    tree = tree_of(language, source)
    cursor = tree_sitter.QueryCursor(_tools(language)[1])
    found = set()
    for node in cursor.captures(tree.root_node).get("name", ()):
        whole = node.parent
        found.add(
            (
                whole.start_point[0] + 1,
                whole.end_point[0] + 1,
                _text(node),
                _KINDS.get(whole.type, "function"),
            )
        )
    return [(name, kind, first, last) for first, last, name, kind in sorted(found)]


def words(source):
    """Every word of `source`, in code, text and comments alike."""
    return {word.decode("utf-8", "replace") for word in _WORD.findall(source)}


def uses(language, source, name):
    """The lines that use `name` as an identifier, in order."""
    sought = name.encode()
    lines, pending = set(), [tree_of(language, source).root_node]
    while pending:
        node = pending.pop()
        # Whole parts of the tree without the name are passed over.
        if sought not in source[node.start_byte : node.end_byte]:
            continue
        if node.child_count:
            pending.extend(node.children)
        elif "identifier" in node.type and node.text == sought:
            lines.add(node.start_point[0] + 1)
    return sorted(lines)


def read_source(path):
    """A source file's change mark and bytes; None for a link, a file over
    MAX_FILE_BYTES or one that cannot be read."""
    try:
        found = os.lstat(path)
        if not stat.S_ISREG(found.st_mode) or found.st_size > MAX_FILE_BYTES:
            return None
        with open(path, "rb") as stream:
            return (found.st_mtime_ns, found.st_size), stream.read()
    except OSError:
        return None


def parse_file(folder, name):
    """(name, change mark, definitions, words) of a file, the last three None
    where it is left out (read_source)."""
    read = read_source(os.path.join(folder, name))
    if read is None:
        return name, None, None, None
    mark, source = read
    return name, mark, definitions(language_of(name), source), list(words(source))


def main():
    folder, *names = (
        os.fsdecode(name) for name in sys.stdin.buffer.read().split(b"\0") if name
    )
    for start in range(0, len(names), _BATCH):
        batch = [parse_file(folder, name) for name in names[start : start + _BATCH]]
        marshal.dump(batch, sys.stdout.buffer)
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
