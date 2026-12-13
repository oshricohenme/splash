"""The draft: the new text of the files one reply edits, held in memory until
the agent is sent all of it at once."""

import contextlib
import dataclasses
import os
import stat
from dataclasses import dataclass

from .edits import EditError, Replace, Write, apply
from .parse import MAX_FILE_BYTES


class Unread(Exception):
    """Why an edit passes to the agent as the model wrote it."""


def _open(path, flags):
    # A pipe would block until somebody writes to it.
    return os.open(path, flags | os.O_NONBLOCK)


def read_file(path):
    """A file's text with its line ends as newlines, as agents show it to the
    model, and whether they are Windows ones; None for a file that does not
    exist. Raises Unread."""
    try:
        with open(path, "rb", opener=_open) as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise Unread("not a regular file")
            data = stream.read(MAX_FILE_BYTES + 1)
    except FileNotFoundError:
        return None, False
    except (OSError, ValueError) as error:
        raise Unread("unreadable file") from error
    if len(data) > MAX_FILE_BYTES:
        raise Unread("large file")
    windows = data.count(b"\r\n")
    if windows and windows != data.count(b"\n"):
        raise Unread("mixed line ends")
    try:
        return data.decode().replace("\r\n", "\n"), bool(windows)
    except UnicodeDecodeError as error:
        raise Unread("not a text file") from error


def _made(edit, text, windows, repair):
    """The text after an edit, and whether its line ends are Windows ones: the
    model may write those itself. Raises EditError and Unread."""
    after = apply(edit, text, repair)
    if after is None or "\r\n" not in after:
        return after, windows
    if not windows and (text is not None or after.count("\r\n") != after.count("\n")):
        raise Unread("mixed line ends")
    return after.replace("\r\n", "\n"), True


def read_text(path):
    return read_file(path)[0]


@dataclass(frozen=True)
class File:
    # As the model first named it.
    name: str
    before: str | None
    after: str | None
    edits: tuple = ()
    windows: bool = False

    @property
    def everywhere(self):
        """The one edit that changes every place of a text, which says more
        in one call than a call for each place; None for any other change."""
        if len(self.edits) == 1 and isinstance(edit := self.edits[0], Replace):
            if edit.every and edit.old and edit.old in (self.before or ""):
                return edit
        return None


class Draft:
    def __init__(self, roots, repository, folder, repair):
        self.roots, self.repository, self.repair = roots, repository, repair
        # Where relative paths start; None where the agent does not say.
        self.folder = folder
        self.files = {}
        # The model's own calls, (name, arguments), which are sent where the
        # server cannot write the batch.
        self.calls = []

    def __bool__(self):
        return bool(self.calls)

    def take(self, call, edits):
        """Make the edits of one call, all or none, and say how many had to be
        repaired. Raises EditError where one does not fit and Unread where a
        file is not the server's to read."""
        staged, repaired = {}, 0
        for edit in edits:
            if self.folder is None and not os.path.isabs(edit.path):
                raise Unread("relative path, and no working directory")
            path = self.roots.resolve(self.folder, edit.path)
            if path is None:
                raise Unread("outside the code roots")
            path = self._known(path, staged)
            file = staged.get(path) or self.files.get(path)
            if file is None:
                text, windows = read_file(path)
                file = File(edit.path, text, text, windows=windows)
            after, windows = _made(edit, file.after, file.windows, self.repair)
            # It fitted although the file does not hold its old text.
            if isinstance(edit, Replace) and edit.old not in (file.after or ""):
                repaired += 1
            staged[path] = dataclasses.replace(
                file, after=after, edits=(*file.edits, edit), windows=windows
            )
        self.files.update(staged)
        self.calls.append(call)
        return repaired

    def _known(self, path, staged):
        """The path the draft has the same file under: on most Macs one file
        has its name in any letter case."""
        for known in (*staged, *self.files):
            if known != path and str(known).lower() == str(path).lower():
                with contextlib.suppress(OSError):
                    if os.path.samefile(known, path):
                        return known
        return path

    def texts(self):
        """The draft's files in the repository, by their names in it."""
        return {
            path.relative_to(self.repository).as_posix(): file.after
            for path, file in self.files.items()
            if self.repository is not None and path.is_relative_to(self.repository)
        }

    def settle(self):
        """The files to change, as they are on disk now and as they become.
        Edits to a file that changed are
        made again on its new text. Raises EditError or Unread where they no
        longer fit: a whole new text would undo the other change."""
        for path, file in self.files.items():
            found, windows = read_file(path)
            if found == file.before:
                continue
            if any(isinstance(edit, Write) for edit in file.edits):
                raise EditError(f"{file.name} changed on disk.")
            after = found
            for edit in file.edits:
                after, windows = _made(edit, after, windows, self.repair)
            self.files[path] = dataclasses.replace(
                file, before=found, after=after, windows=windows
            )
        return [file for file in self.files.values() if file.before != file.after]
