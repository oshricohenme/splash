"""The draft: the new text of the files one reply edits, held in memory until
the agent is sent all of it at once."""

import dataclasses
from dataclasses import dataclass

from .edits import EditError, Replace, Write, apply
from .parse import MAX_FILE_BYTES


class Unread(Exception):
    """Why an edit passes to the agent as the model wrote it."""


def read_text(path):
    """A file's text with its line ends as newlines, as agents show it to the
    model; None for a file that does not exist. Raises Unread."""
    try:
        with open(path, "rb") as stream:
            data = stream.read(MAX_FILE_BYTES + 1)
    except FileNotFoundError:
        return None
    except OSError as error:
        raise Unread("unreadable file") from error
    if len(data) > MAX_FILE_BYTES:
        raise Unread("large file")
    try:
        return data.decode().replace("\r\n", "\n")
    except UnicodeDecodeError as error:
        raise Unread("not a text file") from error


@dataclass(frozen=True)
class File:
    # As the model first named it.
    name: str
    before: str | None
    after: str | None
    edits: tuple = ()


class Draft:
    def __init__(self, roots, repository, repair):
        self.roots, self.repository, self.repair = roots, repository, repair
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
            path = self.roots.resolve(self.repository, edit.path)
            if path is None:
                raise Unread("outside the code roots")
            file = staged.get(path) or self.files.get(path)
            if file is None:
                text = read_text(path)
                file = File(edit.path, text, text)
            after = apply(edit, file.after, self.repair)
            # It fitted although the file does not hold its old text.
            if isinstance(edit, Replace) and edit.old not in (file.after or ""):
                repaired += 1
            staged[path] = dataclasses.replace(
                file, after=after, edits=(*file.edits, edit)
            )
        self.files.update(staged)
        self.calls.append(call)
        return repaired

    def texts(self):
        """The draft's files in the repository, by their names in it."""
        return {
            path.relative_to(self.repository).as_posix(): file.after
            for path, file in self.files.items()
            if self.repository is not None and path.is_relative_to(self.repository)
        }

    def settle(self):
        """The changes to make to the files as they are on disk now, each a
        name and the text before and after. Edits to a file that changed are
        made again on its new text. Raises EditError or Unread where they no
        longer fit: a whole new text would undo the other change."""
        for path, file in self.files.items():
            found = read_text(path)
            if found == file.before:
                continue
            if any(isinstance(edit, Write) for edit in file.edits):
                raise EditError(f"{file.name} changed on disk.")
            after = found
            for edit in file.edits:
                after = apply(edit, after, self.repair)
            self.files[path] = dataclasses.replace(file, before=found, after=after)
        return [
            (file.name, file.before, file.after)
            for file in self.files.values()
            if file.before != file.after
        ]
