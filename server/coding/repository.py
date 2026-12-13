"""Which repository a conversation is about, and what of it may be read."""

import json
import os
import re
import stat
import subprocess
from pathlib import Path

# Where a path mentioned in prose, a quote or JSON ends.
_PATH_END = re.compile(r"[\s\"'`<>|*?,;:(){}\[\]\\]")
# The mentions of a root one text is searched for, the latest first.
_MENTIONS = 32
# How agents name the folder that relative paths start from.
_WORKING_FOLDER = re.compile(
    r"(?:working directory|current directory|\bcwd)\b[^\n/]{0,20}(/[^\n\"'`<>]*)",
    re.IGNORECASE,
)
# A repository's own settings may name programs for git to run: for a watch of
# its files, and to fetch what a partial clone lacks. None runs.
GIT_ENVIRONMENT = {
    "GIT_ALLOW_PROTOCOL": "none",
    "GIT_NO_LAZY_FETCH": "1",
    "GIT_CONFIG_COUNT": "1",
    "GIT_CONFIG_KEY_0": "core.fsmonitor",
    "GIT_CONFIG_VALUE_0": "false",
}


# Whose words tell where the agent works: not a file's, a program's or, but for
# the tag agents use, a user's.
_AGENTS = ("system", "developer")
_FOLDER_TAG = re.compile(r"<cwd>([^\n<]*)</cwd>")


class RepositoryError(Exception):
    """Why a repository cannot be read, in words for the model."""


def scan(repository, wanted, seconds=20):
    """The files of a repository that git does not ignore and whose name
    `wanted` takes, each with a mark that changes when it does. Links are left
    out, and what lies behind a linked folder: they can lead anywhere."""
    command = ["git", "-C", os.fspath(repository), "ls-files", "-z"]
    command += ["--cached", "--others", "--exclude-standard"]
    environment = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    environment |= GIT_ENVIRONMENT
    try:
        done = subprocess.run(
            command, capture_output=True, env=environment, timeout=seconds, check=True
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise RepositoryError("the repository's files could not be listed") from error
    marks, inside = {}, {}
    for name in {os.fsdecode(name) for name in done.stdout.split(b"\0") if name}:
        if not wanted(name):
            continue
        path = os.path.join(repository, name)
        folder = os.path.dirname(path)
        if folder not in inside:
            inside[folder] = os.path.realpath(folder) == folder
        try:
            found = os.lstat(path)
        except OSError:
            continue
        if inside[folder] and stat.S_ISREG(found.st_mode):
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

    def resolve(self, folder, name):
        """The file `name` names, absolute or from `folder`; None where it
        lies outside the roots or is no path at all."""
        try:
            path = Path(os.path.realpath(os.path.join(folder or "/", name)))
        except (OSError, ValueError):
            return None
        return path if self.contains(path) else None

    def repository_of(self, path):
        """The repository that holds `path`, which need not exist."""
        try:
            folder = Path(os.path.realpath(path))
            while self.contains(folder):
                if (folder / ".git").exists():
                    return folder
                folder = folder.parent
        except (OSError, ValueError):
            # Text that only looks like a path, or a folder closed to us.
            pass
        return None

    def working_folder(self, messages):
        """The folder that relative paths start from, where the agent names
        one and only one; None where that is not certain, as with a mention
        that is no folder inside the roots."""
        found = set()
        for message in messages:
            role = message.get("role") if isinstance(message, dict) else None
            if role not in (*_AGENTS, "user"):
                continue
            pattern = _WORKING_FOLDER if role in _AGENTS else _FOLDER_TAG
            for text in _texts(message):
                for match in pattern.finditer(text):
                    found.add(self._folder(match[1].strip().rstrip(".")))
        return found.pop() if len(found) == 1 else None

    def _folder(self, name):
        path = self.resolve(None, name)
        try:
            return path if path is not None and path.is_dir() else None
        except (OSError, ValueError):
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
