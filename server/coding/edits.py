"""The edits agents' tools make: read from a model's calls, applied to text in
memory, and written back as calls that make the same change."""

import difflib
import itertools
import re
import subprocess
import tempfile
from dataclasses import dataclass, field

_PATH = ("file_path", "filePath", "path", "filename")
_OLD = ("old_string", "oldString", "old_str", "old_text", "oldText")
_NEW = ("new_string", "newString", "new_str", "new_text", "newText")
_EVERY = ("replace_all", "replaceAll")
_CONTENT = ("content", "contents", "file_text")
_PATCH = ("input", "patch", "patchText", "patch_text")
# A line copied with the number a read tool showed before it.
_NUMBERED = re.compile(r"[ \t]*(\d+)(?:(\t|→|\|)|(:) ?)")
# Unchanged lines between two changes that go into one call all the same.
_NEAR_LINES = 3
_PATCH_CONTEXT = 3
_SHOWN_LINES = 20
# One file's change in more calls than this goes out whole or as the model
# wrote it.
_MAX_REPLACEMENTS = 40
_DIFF_SECONDS = 2
_DIFFERENCE = re.compile(rb"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", re.MULTILINE)


class EditError(Exception):
    """Why an edit does not apply, in words for the model."""


@dataclass(frozen=True)
class Replace:
    path: str
    old: str
    new: str
    every: bool = False


@dataclass(frozen=True)
class Write:
    path: str
    content: str


@dataclass(frozen=True)
class Delete:
    path: str


@dataclass(frozen=True)
class Hunk:
    anchors: tuple
    old: tuple
    new: tuple
    at_end: bool = False


@dataclass(frozen=True)
class Patch:
    path: str
    hunks: tuple


# Applying an edit.


def apply(edit, text, repair=True):
    """`text`, None for a file that does not exist, after `edit`: None once
    the file is deleted. Raises EditError."""
    if isinstance(edit, Write):
        return edit.content
    if text is None:
        if isinstance(edit, Replace) and not edit.old:
            return edit.new
        raise EditError(f"{edit.path} does not exist.")
    if isinstance(edit, Delete):
        return None
    if isinstance(edit, Patch):
        return _patched(edit, text)
    return _replaced(edit, text, repair)


def _replaced(edit, text, repair):
    old, new = edit.old, edit.new
    if not old:
        if text:
            raise EditError(f"{edit.path} exists, and the text to replace is empty.")
        return new
    if old == new:
        raise EditError("The old and the new text are the same.")
    count = text.count(old)
    if count == 1 or (count and edit.every):
        return text.replace(old, new)
    if count:
        raise EditError(
            f"The text to replace occurs {count} times in {edit.path}, at lines "
            f"{_lines_of(text, old)}. Include more of the lines around the one "
            "you mean."
        )
    if repair:
        bare_old, bare_new, number = _without_numbers(old, new)
        if bare_old == bare_new:
            raise EditError("The old and the new text are the same.")
        if number is not None and text.count(bare_old) == 1:
            if text.count("\n", 0, text.find(bare_old)) + 1 == number:
                return text.replace(bare_old, bare_new)
        elif (fitted := _fitted(text, bare_old, bare_new, number)) is not None:
            return fitted
    raise EditError(f"The text to replace is not in {edit.path}.{_closest(text, old)}")


def _lines_of(text, old):
    found, start = [], text.find(old)
    while start >= 0 and len(found) < 20:
        found.append(str(text.count("\n", 0, start) + 1))
        start = text.find(old, start + len(old))
    return ", ".join(found)


def _without_numbers(old, new):
    """The texts without line numbers, and the number of the first line of
    `old`, where all its lines are numbered and count up by one. A new text
    that is numbered in part, or otherwise, is ambiguous: the edit is left as
    it is, with None for the number."""

    def numbers(text):
        """What each line's number gives for the first line, with the sign
        after it; None for a line without."""
        return {
            None
            if (found := _NUMBERED.match(line)) is None
            else (int(found[1]) - index, found[2] or found[3])
            for index, line in enumerate(text.split("\n"))
            if line.strip()
        }

    def bare(text):
        return "\n".join(_NUMBERED.sub("", line, count=1) for line in text.split("\n"))

    first = numbers(old)
    if len(first) != 1 or None in first:
        return old, new, None
    copied = numbers(new)
    ((number, sign),) = first
    if copied == first:
        return bare(old), bare(new), number
    if all(found is None or found[1] != sign for found in copied):
        return bare(old), new, number
    return old, new, None


def _lead(line):
    return line[: len(line) - len(line.lstrip(" \t"))]


def _with_tabs(line, width):
    lead = _lead(line)
    return lead.replace(" " * width, "\t") + line[len(lead) :]


def _shift(old, found):
    """What turns the indentation of the lines `old` into that of the lines
    `found`, the same for all: a function of a line, None where it does not
    apply to it. None where nothing does."""
    pairs = [(o, f) for o, f in zip(old, found, strict=True) if o.strip()]
    for width in (0, 4, 2, 8):

        def tabs(line, width=width):
            return _with_tabs(line, width) if width else line

        mine, theirs = _lead(tabs(pairs[0][0])), _lead(pairs[0][1])
        if theirs.endswith(mine):
            added = theirs[: len(theirs) - len(mine)]

            def shift(line, added=added, tabs=tabs):
                return added + tabs(line)

        elif mine.endswith(theirs):
            removed = mine[: len(mine) - len(theirs)]

            def shift(line, removed=removed, tabs=tabs):
                line = tabs(line)
                return line.removeprefix(removed) if line.startswith(removed) else None

        else:
            continue
        if all((shift(o) or "").rstrip() == f.rstrip() for o, f in pairs):
            return shift
    return None


def _fitted(text, old, new, number=None):
    """`text` with `new` for the one place whose lines are those of `old` but
    for trailing spaces and an even shift of the indentation; None where
    there is no such place, more than one, or one that is not at the line
    `number`."""
    if old.endswith("\n") and new.endswith("\n"):
        old, new = old[:-1], new[:-1]
    sought, lines = old.split("\n"), text.split("\n")
    bare = [line.strip() for line in sought]
    if not any(bare):
        return None
    stripped = [line.strip() for line in lines]
    places = []
    for start in range(len(lines) - len(sought) + 1):
        if stripped[start] == bare[0] and (stripped[start : start + len(bare)] == bare):
            shift = _shift(sought, lines[start : start + len(sought)])
            if shift is not None:
                places.append((start, shift))
    if len(places) != 1:
        return None
    start, shift = places[0]
    if number is not None and start + 1 != number:
        return None
    shifted = [shift(line) if line.strip() else line for line in new.split("\n")]
    if None in shifted:
        return None
    return "\n".join([*lines[:start], *shifted, *lines[start + len(sought) :]])


def _closest(text, old):
    """The lines of `text` most like `old`, with their numbers."""
    lines, sought = text.split("\n"), [line.strip() for line in old.split("\n")]
    while sought and not sought[0]:
        sought.pop(0)
    if not sought:
        return ""
    stripped = [line.strip() for line in lines]
    start, best = None, 0
    for index in range(len(lines)):
        same = sum(
            bool(a) and a == b
            for a, b in zip(sought, stripped[index : index + len(sought)], strict=False)
        )
        if same > best:
            start, best = index, same
    if start is None:
        if len(sought[0]) > 500:
            return ""
        short = {line for line in stripped if len(line) <= 1000}
        if len(short) > 20000:
            return ""
        near = difflib.get_close_matches(sought[0], short, 1, 0.6)
        if not near:
            return ""
        start = stripped.index(near[0])
    shown = lines[start : start + min(len(sought) + 1, _SHOWN_LINES)]
    return " The closest lines are, with their numbers:\n" + "\n".join(
        f"{start + offset + 1}: {line}" for offset, line in enumerate(shown)
    )


# apply_patch's format.


def read_patch(text):
    """The edits of an apply_patch patch; None where it is none this reads, a
    patch that renames a file among them."""
    lines = text.strip("\n").split("\n")
    try:
        lines = lines[lines.index("*** Begin Patch") + 1 : lines.index("*** End Patch")]
    except ValueError:
        return None
    edits, index = [], 0
    while index < len(lines):
        head, _, path = lines[index].partition(" File: ")
        index += 1
        body = []
        while index < len(lines) and not re.match(
            r"\*\*\* (Add|Delete|Update) File: ", lines[index]
        ):
            body.append(lines[index])
            index += 1
        path = path.strip()
        if not path:
            return None
        if head == "*** Add":
            if not all(line.startswith("+") for line in body):
                return None
            edits.append(Write(path, "".join(line[1:] + "\n" for line in body)))
        elif head == "*** Delete":
            edits.append(Delete(path))
        elif head == "*** Update":
            hunks = _hunks(body)
            if not hunks:
                return None
            edits.append(Patch(path, hunks))
        else:
            return None
    return edits or None


def _hunks(body):
    hunks, anchors, old, new, at_end = [], [], [], [], False

    def close():
        nonlocal anchors, old, new, at_end
        if old or new:
            hunks.append(Hunk(tuple(anchors), tuple(old), tuple(new), at_end))
            anchors, old, new, at_end = [], [], [], False

    for line in body:
        if line.startswith("@@"):
            close()
            if anchor := line[2:].removeprefix(" "):
                anchors.append(anchor)
        elif line == "*** End of File":
            at_end = True
        elif line.startswith(("+", "-", " ")) or not line:
            if not line.startswith("+"):
                old.append(line[1:])
            if not line.startswith("-"):
                new.append(line[1:])
        else:
            # A rename among them.
            return None
    close()
    return tuple(hunks)


def _sought(lines, pattern, start, at_end=False):
    """Where `pattern` stands in `lines` from `start` on, as apply_patch finds
    it: exactly, else but for trailing spaces, else for any outer ones."""
    last = len(lines) - len(pattern)
    for form in (str, str.rstrip, str.strip):
        wanted = [form(line) for line in pattern]
        places = range(start, last + 1)
        for place in (last, *places) if at_end and last >= start else places:
            if [form(line) for line in lines[place : place + len(pattern)]] == wanted:
                return place
    return None


def _patched(patch, text):
    lines = text.split("\n")
    # Every patched file ends with a newline.
    if lines[-1] == "":
        lines.pop()
    result, cursor = [], 0
    for hunk in patch.hunks:
        start = cursor
        for anchor in hunk.anchors:
            place = _sought(lines, [anchor], start)
            if place is None:
                raise EditError(f"{patch.path} has no line {anchor!r} to patch after.")
            start = place + 1
        old, new = list(hunk.old), list(hunk.new)
        if not old:
            place = start if hunk.anchors else len(lines)
        else:
            place = _sought(lines, old, start, hunk.at_end)
            if place is None and not old[-1]:
                old.pop()
                if new and not new[-1]:
                    new.pop()
                place = _sought(lines, old, start, hunk.at_end) if old else None
            if place is None:
                wanted = "\n".join(hunk.old)
                raise EditError(
                    f"The lines to patch are not in {patch.path}."
                    f"{_closest(text, wanted)}"
                )
        result += lines[cursor:place] + new
        cursor = place + len(old)
    result += lines[cursor:]
    return "\n".join(result) + "\n" if result else ""


# The agent's tools.


@dataclass(frozen=True)
class _Tool:
    kind: str
    name: str
    keys: dict = field(default_factory=dict)


def _read_tool(function):
    """The edit tool a Chat function declares; None for any other."""
    name = function.get("name")
    schema = function.get("parameters")
    properties = schema.get("properties") if isinstance(schema, dict) else None
    if not isinstance(name, str) or not isinstance(properties, dict):
        return None

    def key(names, of=properties):
        return next((name for name in names if name in of), None)

    required = set(schema.get("required") or ())
    path, lowered = key(_PATH), name.lower()
    if path is None:
        patch = key(_PATCH)
        if patch is not None and "patch" in lowered and required <= {patch}:
            return _Tool("patch", name, {"patch": patch})
        return None
    old, new, every = key(_OLD), key(_NEW), key(_EVERY)
    if old and new and required <= {path, old, new, every}:
        keys = {"path": path, "old": old, "new": new, "every": every}
        return _Tool("replace", name, keys)
    items = properties.get("edits")
    items = items.get("items") if isinstance(items, dict) else None
    inner = items.get("properties") if isinstance(items, dict) else None
    if isinstance(inner, dict) and required <= {path, "edits"}:
        old, new = key(_OLD, inner), key(_NEW, inner)
        if old and new:
            keys = {"path": path, "old": old, "new": new, "every": key(_EVERY, inner)}
            return _Tool("edits", name, keys)
    content = key(_CONTENT)
    if (
        content
        and required <= {path, content}
        and re.search("write|create|save", lowered)
    ):
        return _Tool("write", name, {"path": path, "content": content})
    return None


class EditTools:
    """The edit tools among a Chat request's, by the shape of their
    arguments, whichever agent they are of."""

    def __init__(self, tools):
        found = (
            _read_tool(tool["function"])
            for tool in tools or ()
            if isinstance(tool, dict) and isinstance(tool.get("function"), dict)
        )
        self._tools = {tool.name: tool for tool in found if tool is not None}

    def __bool__(self):
        return bool(self._tools)

    def _of(self, kind):
        return next((t for t in self._tools.values() if t.kind == kind), None)

    def read(self, name, arguments):
        """The edits a call of the tool `name` makes; None where it is no
        edit, or one this does not read: an argument it does not know, such as
        one to append or only to try, can change what the call does."""
        tool = self._tools.get(name)
        if tool is None or not isinstance(arguments, dict):
            return None
        known = {tool.keys.get("path"), *tool.keys.values()}
        if tool.kind == "edits":
            known = {tool.keys["path"], "edits"}
        if not known.issuperset(arguments):
            return None
        if tool.kind == "patch":
            text = arguments.get(tool.keys["patch"])
            return read_patch(text) if isinstance(text, str) else None
        path = arguments.get(tool.keys["path"])
        if not isinstance(path, str) or not path:
            return None
        if tool.kind == "write":
            content = arguments.get(tool.keys["content"])
            return [Write(path, content)] if isinstance(content, str) else None
        items = [arguments] if tool.kind == "replace" else arguments.get("edits")
        if not isinstance(items, list) or not items:
            return None
        edits = []
        for item in items:
            old = item.get(tool.keys["old"]) if isinstance(item, dict) else None
            new = item.get(tool.keys["new"]) if isinstance(item, dict) else None
            if not isinstance(old, str) or not isinstance(new, str):
                return None
            if tool.kind == "edits" and not set(tool.keys.values()).issuperset(item):
                return None
            every = item.get(tool.keys["every"])
            if every not in (None, True, False):
                return None
            edits.append(Replace(path, old, new, every is True))
        return edits

    def calls(self, changes, *, everywhere=None, windows=frozenset()):
        """The calls, as (tool name, arguments), that make `changes`, each a
        path and the file's text before and after, None where it does not
        exist; None where the agent's tools cannot make them. `everywhere`
        has, by path, the one edit that makes a file's change in every place,
        and `windows` the files with Windows line ends."""
        if (tool := self._of("patch")) is not None:
            text = write_patch(changes)
            if text is not None:
                return [(tool.name, {tool.keys["patch"]: text})]
        calls = []
        for path, before, after in changes:
            edit = (everywhere or {}).get(path)
            replace = self._of("replace")
            if edit is not None and replace is not None and replace.keys["every"]:
                keys = replace.keys
                texts = {keys["old"]: edit.old, keys["new"]: edit.new}
                arguments = {keys["path"]: path, **texts, keys["every"]: True}
                calls.append((replace.name, arguments))
                continue
            written = self._change(path, before, after, path in windows)
            if written is None:
                return None
            calls += written
        return calls

    def _change(self, path, before, after, windows):
        if after is None:
            return None
        whole = None
        if (write := self._of("write")) is not None:
            content = after.replace("\n", "\r\n") if windows else after
            keys = write.keys
            whole = [(write.name, {keys["path"]: path, keys["content"]: content})]
        if before is None or not before:
            return whole
        pairs = replacements(before, after)
        if pairs is None or (
            whole is not None and sum(len(old) for old, _ in pairs) > len(before) * 0.6
        ):
            return whole
        if (tool := self._of("replace")) is not None:
            keys = tool.keys
            return [
                (tool.name, {keys["path"]: path, keys["old"]: old, keys["new"]: new})
                for old, new in pairs
            ]
        if (tool := self._of("edits")) is not None:
            keys = tool.keys
            edits = [{keys["old"]: old, keys["new"]: new} for old, new in pairs]
            return [(tool.name, {keys["path"]: path, "edits": edits})]
        return whole


def _differences(old, new):
    """The spans of lines that differ, as (start, end) in each, by `diff`:
    it stays fast on texts that take difflib minutes."""
    numbers = {}

    def listed(lines):
        # A number for each line, so that only whole lines compare.
        found = (numbers.setdefault(line, len(numbers)) for line in lines)
        return "".join(f"{number}\n" for number in found).encode()

    with tempfile.NamedTemporaryFile() as file:
        file.write(listed(old))
        file.flush()
        try:
            done = subprocess.run(
                ["/usr/bin/diff", "-U0", file.name, "-"],
                input=listed(new),
                capture_output=True,
                timeout=_DIFF_SECONDS,
            )
        except (OSError, subprocess.SubprocessError) as error:
            raise EditError("The change could not be compared.") from error
    if done.returncode > 1:
        raise EditError("The change could not be compared.")
    for found in _DIFFERENCE.finditer(done.stdout):
        a, b, c, d = (1 if n is None else int(n) for n in found.groups())
        # An empty span is named by the line before it.
        a, c = a - (b > 0), c - (d > 0)
        yield a, a + b, c, c + d


def _changes(before, after):
    """The spans of lines that differ, near ones joined: [start, end) in
    `before` and in `after`."""
    spans = []
    for a, b, c, d in _differences(before, after):
        if spans and a - spans[-1][1] <= _NEAR_LINES:
            spans[-1][1], spans[-1][3] = b, d
        else:
            spans.append([a, b, c, d])
    return spans


def replacements(before, after):
    """The (old, new) texts that, replaced one by one, turn `before` into
    `after`, each old text in one place when its turn comes; None where there
    are none."""
    old_lines = before.splitlines(keepends=True)
    new_lines = after.splitlines(keepends=True)
    current, pairs = before, []
    spans = _changes(old_lines, new_lines)
    if len(spans) > _MAX_REPLACEMENTS:
        return None
    for start, end, new_start, new_end in spans:
        # Above this change the text is already the new one.
        above, below = new_start, end
        for more in itertools.count():
            old = "".join((*new_lines[above:new_start], *old_lines[start:below]))
            new = "".join((*new_lines[above:new_end], *old_lines[end:below]))
            if old.endswith("\n") and new.endswith("\n"):
                old, new = old[:-1], new[:-1]
            if old.strip() and new.strip() and current.count(old) == 1:
                break
            if above == 0 and below == len(old_lines):
                if old and current.count(old) == 1:
                    break
                return None
            above, below = max(0, above - 2**more), min(len(old_lines), below + 2**more)
        current = current.replace(old, new)
        pairs.append((old, new))
    return pairs if current == after else None


def write_patch(changes):
    """One apply_patch patch that makes `changes` (EditTools.calls); None
    where the format cannot, as for a file without a final newline."""
    lines = ["*** Begin Patch"]
    for path, before, after in changes:
        if after is None:
            lines.append(f"*** Delete File: {path}")
            continue
        if after and not after.endswith("\n"):
            return None
        new = after.split("\n")[:-1]
        if before is None:
            lines += [f"*** Add File: {path}", *(f"+{line}" for line in new)]
            continue
        old = before.split("\n")
        if old[-1] == "":
            old.pop()
        lines.append(f"*** Update File: {path}")
        spans = _changes(old, new)
        for index, (start, end, new_start, new_end) in enumerate(spans):
            # Two changes' contexts do not overlap: a hunk is sought after
            # the one before it.
            floor = spans[index - 1][1] if index else 0
            ceiling = spans[index + 1][0] if index + 1 < len(spans) else len(old)
            above = max(floor, start - _PATCH_CONTEXT)
            below = min(max(end, ceiling - _PATCH_CONTEXT), end + _PATCH_CONTEXT)
            if index + 1 == len(spans):
                below = min(len(old), end + _PATCH_CONTEXT)
            lines.append("@@")
            lines += [f" {line}" for line in old[above:start]]
            lines += [f"-{line}" for line in old[start:end]]
            lines += [f"+{line}" for line in new[new_start:new_end]]
            lines += [f" {line}" for line in old[end:below]]
    text = "\n".join([*lines, "*** End Patch"])
    # The patch is read back as apply_patch reads it: a place its context does
    # not settle would change another.
    edits = read_patch(text)
    if edits is None or len(edits) != len(changes):
        return None
    try:
        made = [
            apply(edit, before)
            for edit, (_, before, _) in zip(edits, changes, strict=True)
        ]
    except EditError:
        return None
    return text if made == [after for _, _, after in changes] else None
