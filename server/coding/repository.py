"""Which repository a conversation is about, and what of it may be read."""

import json
import os
import re
import subprocess
from pathlib import Path

# Where a path mentioned in prose, a quote or JSON ends.
_PATH_END = re.compile(r"[\s\"'`<>|*?,;:(){}\[\]\\]")
# The mentions of a root one text is searched for, the latest first.
_MENTIONS = 32


class RepositoryError(Exception):
    """Why a repository cannot be read, in words for the model."""


def scan(repository, wanted):
    """The files of a repository that git does not ignore and whose name
    `wanted` takes, each with a mark that changes when it does."""
    command = ["git", "-c", "core.fsmonitor=false", "-C", os.fspath(repository)]
    command += ["ls-files", "-z", "--cached", "--others", "--exclude-standard"]
    environment = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    try:
        done = subprocess.run(
            command, capture_output=True, env=environment, timeout=20, check=True
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise RepositoryError("the repository's files could not be listed") from error
    marks = {}
    for name in {os.fsdecode(name) for name in done.stdout.split(b"\0") if name}:
        if wanted(name):
            try:
                found = os.lstat(os.path.join(repository, name))
            except OSError:
                continue
            marks[name] = found.st_mtime_ns, found.st_size
    return marks


def _texts(message):
    """The texts of a Chat message, the latest first."""
    for call in reversed(message.get("tool_calls") or []):
        function = call.get("function") if isinstance(call, dict) else None
        arguments = function.get("arguments") if isinstance(function, dict) else None
        if arguments:
            yield (
                arguments
                if isinstance(arguments, str)
                else json.dumps(arguments, ensure_ascii=False)
            )
    content = message.get("content")
    if isinstance(content, str):
        yield content
    elif isinstance(content, list):
        for part in reversed(content):
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                yield part["text"]


class Roots:
    """The folders --code-root names: nothing outside them is read, links
    resolved."""

    def __init__(self, paths):
        given = [Path(os.path.abspath(path)) for path in paths]
        self.folders = tuple(path.resolve() for path in given)
        # A conversation names a folder as it was given or as it resolves.
        self._spellings = {os.fspath(path) for path in (*given, *self.folders)}

    def contains(self, path):
        path = Path(path)
        return any(path.is_relative_to(folder) for folder in self.folders)

    def resolve(self, repository, name):
        """The file `name` names, absolute or from `repository`; None where
        it lies outside the roots or a relative name has no repository."""
        if not os.path.isabs(name):
            if repository is None:
                return None
            name = os.path.join(repository, name)
        path = Path(os.path.realpath(name))
        return path if self.contains(path) else None

    def repository_of(self, path):
        """The repository that holds `path`, which need not exist."""
        folder = Path(os.path.realpath(path))
        while self.contains(folder):
            if (folder / ".git").exists():
                return folder
            folder = folder.parent
        return None

    def repository(self, messages):
        """The repository of the latest path in the conversation that lies in
        one: an agent names its working directory in its first message."""
        for message in reversed(messages):
            if not isinstance(message, dict):
                continue
            for text in _texts(message):
                found = self._mentioned(text)
                if found is not None:
                    return found
        return None

    def _mentioned(self, text):
        end = len(text)
        for _ in range(_MENTIONS):
            start = max(text.rfind(root, 0, end) for root in self._spellings)
            if start < 0:
                return None
            stop = _PATH_END.search(text, start)
            path = text[start : stop.start() if stop else len(text)]
            found = self.repository_of(path.rstrip("./"))
            if found is not None:
                return found
            end = start
        return None
