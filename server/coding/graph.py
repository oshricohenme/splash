"""The code graph: what a repository defines and which files use each name,
held in memory and brought up to date before every lookup."""

import marshal
import os
import subprocess
import sys
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import parse

KINDS = ("definition", "references", "outline", "search")
MAX_GRAPHS = 4
# About 2,000 tokens of code.
# ponytail: characters, not tokens; count with the tokenizer if answers of
# dense code come out much over 2,000.
MAX_ANSWER_CHARACTERS = 6000
_MAX_DEFINITION_LINES = 120
_MAX_USES = 60
_MAX_NAMES = 60
_WORKERS = 4
# Fewer changed files than this parse here: a worker takes longer to start.
_WORKER_FILES = 48


class GraphError(Exception):
    """Why a repository cannot be read, in words for the model."""


def _tracked(repository):
    """The repository's source files that git does not ignore."""
    command = ["git", "-c", "core.fsmonitor=false", "-C", os.fspath(repository)]
    command += ["ls-files", "-z", "--cached", "--others", "--exclude-standard"]
    environment = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    try:
        done = subprocess.run(
            command, capture_output=True, env=environment, timeout=20, check=True
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise GraphError("the repository's files could not be listed") from error
    names = {os.fsdecode(name) for name in done.stdout.split(b"\0") if name}
    return {name for name in names if parse.language_of(name) is not None}


def _parse_in_worker(folder, names):
    process = subprocess.Popen(
        [sys.executable, "-I", parse.__file__],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    with process:
        process.stdin.write(b"\0".join(map(os.fsencode, (folder, *names))))
        process.stdin.close()
        while True:
            try:
                yield from marshal.load(process.stdout)
            except EOFError:
                break
    if process.returncode:
        raise GraphError("the repository's files could not be parsed")


def _by_relevance(path):
    """Tests and generated code after the code they are about."""
    lowered = path.lower()
    return ("test" in lowered) + ("generated" in lowered or ".pb." in lowered), path


class _Answer:
    """Lines up to MAX_ANSWER_CHARACTERS; the rest are counted."""

    def __init__(self):
        self.lines, self.size, self.left_out = [], 0, 0

    def add(self, text):
        if self.left_out or self.size + len(text) > MAX_ANSWER_CHARACTERS:
            self.left_out += 1
            return False
        self.lines.append(text)
        self.size += len(text) + 1
        return True

    def text(self, more=0, what="results"):
        more += self.left_out
        if more:
            self.lines.append(f"({more} more {what} left out; ask for less at once)")
        return "\n".join(self.lines)


class Graph:
    def __init__(self, repository):
        self.repository = Path(repository)
        self._lock = threading.Lock()
        # By file: its change mark and its definitions.
        self._files = {}
        # By name: the files that define it, and those whose text holds it. A
        # changed file may stay under words it lost: a lookup reads the file.
        self._defining, self._holding = {}, {}
        # The files parsed before, which may still stand under their words.
        self._seen = set()

    def lookup(self, kind, query, draft=None):
        """The answer to `kind` (KINDS) of `query`. `draft` is the text of
        edited files, by name, in place of what the disk holds."""
        draft = {
            name: text.encode()
            for name, text in (draft or {}).items()
            if text is not None and parse.language_of(name) is not None
        }
        query = query.strip()
        if kind not in KINDS:
            return f"kind must be one of {', '.join(KINDS)}."
        if not query:
            return "query must not be empty."
        with self._lock:
            try:
                self._refresh()
            except GraphError as error:
                return f"No answer: {error}. Use your other tools."
            return getattr(self, f"_{kind}")(query, draft)

    def refresh(self):
        with self._lock:
            self._refresh()

    def stats(self):
        return {
            "repository": os.fspath(self.repository),
            "files": len(self._files),
            "names": len(self._defining),
        }

    # Keeping up with the disk.

    def _refresh(self):
        names = _tracked(self.repository)
        for name in self._files.keys() - names:
            self._forget(name)
        changed = []
        for name in names:
            try:
                found = os.lstat(self.repository / name)
                mark = (found.st_mtime_ns, found.st_size)
            except OSError:
                self._forget(name)
                continue
            known = self._files.get(name)
            if known is None or known[0] != mark:
                changed.append(name)
        for name, mark, defined, words in self._parsed(sorted(changed)):
            self._forget(name)
            if mark is not None:
                self._learn(name, mark, defined, words)

    def _parsed(self, names):
        folder = os.fspath(self.repository)
        if len(names) < _WORKER_FILES:
            yield from (parse.parse_file(folder, name) for name in names)
            return
        shares = [names[start::_WORKERS] for start in range(_WORKERS)]
        with ThreadPoolExecutor(_WORKERS) as pool:
            results = [
                pool.submit(lambda share: list(_parse_in_worker(folder, share)), share)
                for share in shares
            ]
            for result in results:
                yield from result.result()

    def _learn(self, name, mark, defined, words):
        name = sys.intern(name)
        defined = [(sys.intern(word), *rest) for word, *rest in defined]
        self._files[name] = mark, defined
        for word in {word for word, *_ in defined}:
            self._defining.setdefault(word, []).append(name)
        seen = name in self._seen
        self._seen.add(name)
        for word in words:
            holding = self._holding.setdefault(sys.intern(word), [])
            if not seen or name not in holding:
                holding.append(name)

    def _forget(self, name):
        known = self._files.pop(name, None)
        if known is None:
            return
        for word in {word for word, *_ in known[1]}:
            defining = self._defining[word]
            defining.remove(name)
            if not defining:
                del self._defining[word]

    # Answering.

    def _source(self, name, draft):
        if name in draft:
            return draft[name]
        read = parse.read_source(self.repository / name)
        return b"" if read is None else read[1]

    def _defined_in(self, name, draft):
        if name in draft:
            return parse.definitions(parse.language_of(name), draft[name])
        known = self._files.get(name)
        return known[1] if known else []

    def _found(self, word, draft):
        """Where `word` is defined: (file, kind, first line, last line)."""
        names = {*self._defining.get(word, ()), *draft}
        return [
            (name, *rest)
            for name in sorted(names, key=_by_relevance)
            for defined, *rest in self._defined_in(name, draft)
            if defined == word
        ]

    def _unknown(self, word, draft):
        near = self._matching(word, draft)[:8]
        hint = f" Similar names: {', '.join(near)}." if near else ""
        return f"No definition of {word!r} in this repository.{hint}"

    def _definition(self, query, draft):
        # Type.method and package.Function: the name, what holds it first.
        *holders, word = query.replace("::", ".").replace("#", ".").split(".")
        found = self._found(word, draft)
        if not found:
            return self._unknown(word, draft)
        answer, texts = _Answer(), []
        for name, kind, first, last in found:
            lines = self._source(name, draft).decode("utf-8", "replace").splitlines()
            code = lines[first - 1 : min(last, first - 1 + _MAX_DEFINITION_LINES)]
            held = bool(holders) and (
                holders[-1] in name or any(holders[-1] in line for line in code[:1])
            )
            if (rest := last - first + 1 - len(code)) > 0:
                code.append(f"... {rest} more lines")
            heading = f"{name}:{first}-{last} ({kind})"
            texts.append((not held, "\n".join((heading, *code, ""))))
        texts.sort(key=lambda item: item[0])
        if len(texts) > 1:
            answer.add(f"{len(texts)} definitions have the name {word}:")
        for _, text in texts:
            if not answer.add(text) and len(answer.lines) <= 1:
                answer.left_out = 0
                answer.add(text[: MAX_ANSWER_CHARACTERS - 200] + "\n...")
        return answer.text(what="definitions")

    def _references(self, query, draft):
        word = query.replace("::", ".").replace("#", ".").split(".")[-1]
        names = {*self._holding.get(word, ()), *draft}
        names = [name for name in names if name in self._files or name in draft]
        names.sort(key=_by_relevance)
        answer, count, sought = _Answer(), 0, word.encode()
        answer.add(f"Uses of the name {word}, matched by name:")
        for index, name in enumerate(names):
            source = self._source(name, draft)
            if sought not in source:
                continue
            defined = self._defined_in(name, draft)
            lines = source.decode("utf-8", "replace").splitlines()
            for line in parse.uses(parse.language_of(name), source, word):
                if count >= _MAX_USES or answer.left_out:
                    return answer.text(len(names) - index, "files with the name")
                holders = [
                    (last - first, holder)
                    for holder, _, first, last in defined
                    if first <= line <= last and (holder != word or first != line)
                ]
                inside = f" in {min(holders)[1]}" if holders else ""
                text = lines[line - 1].strip()[:200] if line <= len(lines) else ""
                count += 1
                answer.add(f"{name}:{line}{inside}: {text}")
        if not count:
            return f"The name {word!r} is not used in this repository."
        return answer.text()

    def _outline(self, query, draft):
        name = query
        if os.path.isabs(name):
            name = os.path.relpath(os.path.realpath(name), self.repository)
        name = os.path.normpath(name)
        if name not in self._files and name not in draft:
            base = os.path.basename(name)
            near = sorted(n for n in self._files if os.path.basename(n) == base)[:8]
            hint = f" Files with that name: {', '.join(near)}." if near else ""
            return f"No source file {name!r} in this repository.{hint}"
        answer = _Answer()
        answer.add(f"{name} defines:")
        for word, kind, first, last in self._defined_in(name, draft):
            answer.add(f"{first}-{last} {kind} {word}")
        return answer.text()

    def _matching(self, text, draft):
        sought = text.lower()
        names = {*self._defining}
        for name in draft:
            names.update(word for word, *_ in self._defined_in(name, draft))
        found = [name for name in names if sought in name.lower()]
        return sorted(
            found,
            key=lambda name: (not name.lower().startswith(sought), len(name), name),
        )

    def _search(self, query, draft):
        names = self._matching(query, draft)
        if not names:
            return f"No name in this repository contains {query!r}."
        answer = _Answer()
        for word in names[:_MAX_NAMES]:
            for name, kind, first, _ in self._found(word, draft)[:3]:
                answer.add(f"{word}: {name}:{first} ({kind})")
        return answer.text(max(0, len(names) - _MAX_NAMES), "names")


class Graphs:
    """The graphs of the repositories used last, at most MAX_GRAPHS."""

    def __init__(self):
        self._graphs = OrderedDict()
        self._lock = threading.Lock()

    def get(self, repository):
        with self._lock:
            graph = self._graphs.pop(repository, None) or Graph(repository)
            self._graphs[repository] = graph
            while len(self._graphs) > MAX_GRAPHS:
                self._graphs.popitem(last=False)
            return graph

    def stats(self):
        with self._lock:
            graphs = list(self._graphs.values())
        return [graph.stats() for graph in graphs]
